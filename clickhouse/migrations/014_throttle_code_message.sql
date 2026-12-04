-- Apply after 013_throttle_kind.sql. Preserve stored rows and Kafka consumer groups.
--
-- air.attempts already keeps the kind of a 429 (013_throttle_kind.sql): the
-- subtype that tells a per-minute window from a daily quota from an exhausted
-- budget, and the health worker's ban length is chosen by it. The kind is a
-- fixed vocabulary, and that is what makes it useful -- and what makes it
-- lossy. "per_minute" does not say whether the provider called it
-- "rate_limit_exceeded" or "Throttling.BurstRate", and it does not keep the
-- provider's own words at all.
--
-- That gap shows exactly where the history matters most. A 429 a retry
-- recovered never gets a saved response body: `raw_bodies` is keyed by the
-- request and `kafka.raw_bodies.store_only_errors=true` keeps only requests
-- that failed whole, so a recovered limit's row says "per_minute" and nothing
-- else. The provider's code and message are the evidence that the row is
-- missing, and the admin page cannot show them for the limits that were
-- handled -- the ones an operator is usually looking at.
--
-- So the classifier keeps its reading of the body on the attempt beside the
-- kind: the provider's primary error code and its message, as the provider
-- wrote them. They are evidence, not vocabulary -- a provider may change a
-- code at any time and nothing matches on it. The message is bounded to 1024
-- bytes on a rune boundary by the router: the column is for a human reading
-- one row, not a copy of raw_bodies.
--
-- The two travel on the attempt itself, in the spend event's `attempts` (the
-- same list 013 added the kind to). The Kafka engine reads the list as text
-- (air.attempts_kafka) and the view parses it; the view's tuple reads the
-- list BY NAME, so a field the tuple does not know is ignored and a field the
-- tuple names but the event does not carry is its default. The router may
-- write the code before this migration runs (the field is ignored, no attempt
-- is lost) and this migration may run before the router writes it (the
-- columns are empty, the attempt is still there). The order of the two
-- changes does not matter.
--
-- The view is made again with the fields in its tuple: a view's SELECT cannot
-- change under it, and the tuple is in the SELECT. The Kafka engine is NOT
-- made again: it reads the attempts as text and the view parses them, so a
-- new field of an attempt needs columns and a view, not the engine (as 011
-- says of the same pair). The consumer group keeps its name and its offsets,
-- and the messages that arrive while the view is being made again stay in the
-- topic until it reads them.

ALTER TABLE air.attempts
    ADD COLUMN IF NOT EXISTS throttle_code String DEFAULT '' AFTER throttle_kind;

ALTER TABLE air.attempts
    ADD COLUMN IF NOT EXISTS throttle_message String DEFAULT '' AFTER throttle_code;

DROP TABLE IF EXISTS air.attempts_mv;

CREATE MATERIALIZED VIEW air.attempts_mv TO air.attempts AS
SELECT
    start_time,
    end_time,
    request_id,
    air_event_id,
    trace_id,
    service_name,
    server_router_id,
    call_type,
    organization_id,
    team_id,
    api_key_hash,
    model_group,
    request_status,
    request_http_status,
    toUInt8(number) AS attempt,
    a.credential AS credential_name,
    a.exit AS exit,
    a.kind AS kind,
    a.retry_reason AS retry_reason,
    a.http_status AS http_status,
    a.throttle_kind AS throttle_kind,
    a.throttle_code AS throttle_code,
    a.throttle_message AS throttle_message,
    a.upstream_request_id AS upstream_request_id,
    a.error_type AS error_type,
    a.error_message AS error_message,
    ifNull(parseDateTime64BestEffortOrNull(a.start_time, 3), start_time) AS attempt_time,
    a.duration_ms AS duration_ms,
    a.ttfb_ms AS ttfb_ms,
    a.conn_reused AS conn_reused,
    a.is_final AS is_final
FROM
(
    SELECT
        start_time,
        end_time,
        request_id,
        air_event_id,
        trace_id,
        service_name,
        server_router_id,
        call_type,
        organization_id,
        team_id,
        api_key_hash,
        model_group,
        status AS request_status,
        http_status AS request_http_status,
        JSONExtract(attempts, 'Array(Tuple(credential String, exit String, kind String, retry_reason String, http_status UInt16, upstream_request_id String, error_type String, error_message String, start_time String, duration_ms UInt32, ttfb_ms Nullable(UInt32), conn_reused Nullable(UInt8), is_final UInt8, throttle_kind String, throttle_code String, throttle_message String))') AS list
    FROM air.attempts_kafka
    WHERE length(_error) = 0
)
ARRAY JOIN list AS a, arrayEnumerate(list) AS number;
