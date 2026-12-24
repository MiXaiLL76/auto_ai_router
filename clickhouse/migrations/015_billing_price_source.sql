-- Apply after 014_throttle_code_message.sql. Preserve stored rows and Kafka consumer groups.
--
-- Records the tariff a request was actually billed from -- "file" (an
-- organization's model_prices_link) or "db" (an air_price_profile row
-- selected by canary/full rollout, or a DB-only organization's own
-- baseline) -- alongside the price profile's id/SHA-256/version, the same
-- audit trail LiteLLM_SpendLogs.metadata.spend_logs_metadata already
-- carries (billing_profile_id, billing_profile_sha256, billing_price_source,
-- billing_profile_version) for an organization with custom pricing. Empty
-- for every request billed from the default price list, exactly as that
-- metadata object already leaves those keys unset for it.
--
-- See internal/kafkalog.SpendEvent's BillingPriceSource/BillingProfileID/
-- BillingProfileSHA256/BillingProfileVersion doc comment, and
-- internal/proxy/organization_policy.go's applyPriceSourceToLogCtx for how
-- the DB source's fields come to reflect whatever payload was actually
-- charged, not the organization's file-loaded profile.
--
-- The Kafka table engine does not support ALTER ... ADD COLUMN (ClickHouse
-- fails with NOT_IMPLEMENTED), so air.spend_logs_kafka and the materialized
-- view are dropped and recreated, the same as 005_tool_usage_columns.sql;
-- only the MergeTree table is altered in place. No events are lost:
-- consumer offsets are committed in Kafka under kafka_group_name, so the
-- recreated table resumes where the old one stopped as long as
-- kafka_group_name is unchanged.
--
-- The CREATE below uses the reference SETTINGS from
-- clickhouse/init/01_spend_logs.sql. Before running this on a real cluster,
-- copy your current SETTINGS from `SHOW CREATE TABLE air.spend_logs_kafka`
-- (broker list, topic, group name, consumer count) into it, and add the
-- ON CLUSTER clause your deployment needs.
--
-- Run it before (or together with) rolling out the AIR version that emits
-- these fields, with AIR Kafka publishing paused.

DROP TABLE IF EXISTS air.spend_logs_mv;

ALTER TABLE air.spend_logs
    ADD COLUMN IF NOT EXISTS billing_price_source Nullable(String) AFTER provider_reported_cost,
    ADD COLUMN IF NOT EXISTS billing_profile_id Nullable(String) AFTER billing_price_source,
    ADD COLUMN IF NOT EXISTS billing_profile_sha256 Nullable(String) AFTER billing_profile_id,
    ADD COLUMN IF NOT EXISTS billing_profile_version Nullable(String) AFTER billing_profile_sha256;

DROP TABLE IF EXISTS air.spend_logs_kafka;

CREATE TABLE air.spend_logs_kafka
(
    request_id String,
    air_event_id String,
    trace_id String,
    start_time DateTime64(3),
    end_time DateTime64(3),
    completion_start_time Nullable(DateTime64(3)),
    duration_ms UInt32,
    ttft_ms Nullable(UInt32),
    upstream_send_ms Nullable(UInt32),
    retry_ms Nullable(UInt32),
    conn_wait_ms Nullable(UInt32),
    conn_reused Nullable(UInt8),
    ttfb_ms Nullable(UInt32),
    upstream_attempts UInt8,
    exit LowCardinality(String),
    exit_rtt_ms Nullable(UInt32),
    exit_connect_ms Nullable(UInt32),

    call_type String,
    api_base String,
    status LowCardinality(String),
    http_status UInt16,
    error_message Nullable(String),
    error_class LowCardinality(Nullable(String)),

    model String,
    real_model String,
    model_id String,
    model_group String,

    credential_name LowCardinality(String),
    credential_type LowCardinality(String),
    credential_base_url String,
    credential_is_proxy_request UInt8,
    credential_actual_credential_name Nullable(String),

    server_router_id LowCardinality(String),
    server_version String,
    server_commit String,
    service_name LowCardinality(String),

    prompt_tokens UInt32,
    completion_tokens UInt32,
    total_tokens UInt32,
    audio_input_tokens UInt32,
    audio_output_tokens UInt32,
    cached_input_tokens UInt32,
    cached_audio_input_tokens UInt32,
    cache_creation_tokens UInt32,
    cache_creation_5m_tokens UInt32,
    cache_creation_1h_tokens UInt32,
    cache_creation_12h_tokens UInt32,
    cache_type LowCardinality(Nullable(String)),
    cached_output_tokens UInt32,
    reasoning_tokens UInt32,
    accepted_prediction_tokens UInt32,
    rejected_prediction_tokens UInt32,
    image_count UInt32,
    image_tokens UInt32,
    video_input_tokens UInt32,
    output_image_tokens UInt32,
    web_search_requests UInt32,
    web_search_context_size Nullable(String),
    x_search_calls UInt32,
    x_search_posts UInt32,
    x_search_profiles UInt32,
    code_execution_calls UInt32,
    attachment_search_calls UInt32,
    collections_search_calls UInt32,
    mcp_calls UInt32,
    image_tool_generations UInt32,
    image_tool_edits UInt32,

    input_cost Float64,
    output_cost Float64,
    audio_input_cost Float64,
    audio_output_cost Float64,
    reasoning_cost Float64,
    cached_input_cost Float64,
    explicit_cache_read_cost Float64,
    cache_creation_cost Float64,
    cached_output_cost Float64,
    prediction_cost Float64,
    image_cost Float64,
    video_input_cost Float64,
    web_search_cost Float64,
    x_search_cost Float64,
    code_execution_cost Float64,
    attachment_search_cost Float64,
    collections_search_cost Float64,
    image_tool_cost Float64,
    tool_usage_cost Float64,
    total_cost Float64,
    provider_reported_cost Nullable(Float64),

    billing_price_source Nullable(String),
    billing_profile_id Nullable(String),
    billing_profile_sha256 Nullable(String),
    billing_profile_version Nullable(String),

    api_key_hash String,
    user_id String,
    team_id String,
    organization_id String,
    end_user String,
    key_alias Nullable(String),
    user_alias Nullable(String),
    team_alias Nullable(String),
    organization_alias Nullable(String),

    requester_ip String,
    session_id String,
    overhead_ms Float64,
    body_captured UInt8,
    body_request_bytes UInt32,
    body_response_bytes UInt32
)
ENGINE = Kafka
SETTINGS
    kafka_broker_list = 'kafka:29092',
    kafka_topic_list = 'air.spend_logs',
    kafka_group_name = 'clickhouse_air_spend_logs',
    kafka_format = 'JSONEachRow',
    date_time_input_format = 'best_effort',
    kafka_num_consumers = 2,
    kafka_handle_error_mode = 'stream';

CREATE MATERIALIZED VIEW air.spend_logs_mv TO air.spend_logs AS
SELECT * REPLACE (if(tool_usage_cost = 0, web_search_cost, tool_usage_cost) AS tool_usage_cost)
FROM air.spend_logs_kafka;
