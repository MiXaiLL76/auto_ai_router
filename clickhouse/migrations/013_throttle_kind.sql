-- Apply after 012_air_event_id.sql. Preserve stored rows and Kafka consumer groups.
--
-- air.attempts has one row an attempt, and its http_status says only that the
-- provider answered 429. That is not enough: a per-minute window clears in
-- seconds, a daily quota clears tomorrow, and an exhausted budget clears
-- when a human pays -- three opposite reactions behind one status. The
-- attempt's row is where the subtype is looked up afterwards, and it could
-- not say: the attempt keeps the provider's status and its request id, not
-- the provider's free text (011_attempts.sql says so of the error body), and
-- the body is the only place the subtype is written down. So the router
-- classifies the body while it is in hand and puts the word on the attempt.
--
-- The word travels on the attempt itself, in the spend event's `attempts` (a
-- list of objects, one an attempt): the router's event carries it, the Kafka
-- engine reads the list as text (air.attempts_kafka) and the view parses it.
--
-- The column is the kind of the 429 THAT attempt carried, so it may stand on
-- a row whose http_status is 200: a provider that hides a rate limit in the
-- body of a 200 (a stream that opens with an error event) is a 429 the
-- router read out of the body, and the attempt's own status stays the 200
-- the provider answered. A resend (the loop gate's restart, the Gemini
-- long-decode follow-up) is an attempt of its own and has its own row, so
-- its 429 is on its row and not on the row of the attempt it continues. The
-- embeddings fan-out sends one upstream call per input, and those calls are
-- one attempt: one row for all of them, with the kind of the call that got
-- the 429.
--
-- The view's tuple reads the list BY NAME (JSONExtract of a named tuple: the
-- fields are matched by their names, not by their positions), so a field the
-- tuple does not know is ignored and a field the tuple names but the event
-- does not carry is its default. Both directions are safe, and the order of
-- the two changes does not matter: the router may write the kind before this
-- migration runs (the field is ignored, no attempt is lost) and this
-- migration may run before the router writes it (the column is empty, the
-- attempt is still there).
--
-- The view is made again with the field in its tuple: a view's SELECT cannot
-- change under it, and the tuple is in the SELECT. The Kafka engine is NOT
-- made again: it reads the attempts as text and the view parses them, so a
-- new field of an attempt needs a column and a view, not the engine (as 011
-- says of the same pair). The consumer group keeps its name and its offsets,
-- and the messages that arrive while the view is being made again stay in the
-- topic until it reads them.

ALTER TABLE air.attempts
    ADD COLUMN IF NOT EXISTS throttle_kind LowCardinality(String) DEFAULT '' AFTER http_status;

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
        JSONExtract(attempts, 'Array(Tuple(credential String, exit String, kind String, retry_reason String, http_status UInt16, upstream_request_id String, error_type String, error_message String, start_time String, duration_ms UInt32, ttfb_ms Nullable(UInt32), conn_reused Nullable(UInt8), is_final UInt8, throttle_kind String))') AS list
    FROM air.attempts_kafka
    WHERE length(_error) = 0
)
ARRAY JOIN list AS a, arrayEnumerate(list) AS number;
