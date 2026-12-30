# Video generation

AIR exposes an asynchronous Runway video API.

## Public API

| Method       | Path                              |
| ------------ | --------------------------------- |
| POST         | `/v1/videos`                      |
| GET          | `/v1/videos/{id}`                 |
| DELETE       | `/v1/videos/{id}`                 |
| GET and HEAD | `/v1/videos/{id}/content`         |
| POST         | `/v1/media/uploads`               |
| PUT          | `/v1/media/uploads/{id}/object`   |
| POST         | `/v1/media/uploads/{id}/complete` |

`gen4.5` supports text and image input.
`gen4_turbo` requires image input.
Duration is an integer from 2 through 10 seconds.
Text mode accepts `1280:720` and `720:1280`.
Image mode also accepts `1104:832`, `832:1104`, `960:960` and `1584:672`.
Uploaded images are converted to data URIs no larger than 5,000,000 bytes.

## Runtime

The public AIR process authenticates every request through the LiteLLM database.
Organization policies control model admission and provide the exact USD price per output second.
User and team keys without an organization use the models from `video.models` and their `output_cost_per_video_per_second` from `server.model_prices_link`, with the team and key price overrides.
Their jobs and uploads belong to the key: another key gets 404.
A key of an organization without a policy gets 404.
The cost margin of the key's hierarchy (the model name, provider `runway` or `global`) applies to every video job, as it does to text requests.
The master key gets 404, and a key whose team was deleted gets 403.

PostgreSQL stores jobs, immutable pricing snapshots, leases and uploads.
Every AIR replica runs one lease based worker by default.
The worker submits and polls Runway, copies completed artifacts to S3 compatible storage and commits one idempotent SpendLog row.

The stable video job identifier is also the SpendLog request identifier.
A settlement replay therefore cannot create a second charge.

## Configuration

```yaml
video:
  enabled: true
  runway_api_key: os.environ/AIR_VIDEO_RUNWAY_API_KEY
  runway_base_url: https://api.dev.runwayml.com
  runway_api_version: 2024-11-06
  s3_endpoint: https://s3.twcstorage.ru
  s3_region: ru-1
  s3_bucket: a73def9f-143e-4c0e-a7c8-eb36cae1a4be
  s3_access_key: os.environ/AIR_VIDEO_S3_ACCESS_KEY
  s3_secret_key: os.environ/AIR_VIDEO_S3_SECRET_KEY
  s3_prefix: air-video/
  upload_signing_key: os.environ/AIR_VIDEO_UPLOAD_SIGNING_KEY
  poll_interval: 5s
  lease_ttl: 5m
  upload_ttl: 15m
  max_artifact_bytes: 1073741824
  worker_concurrency: 1
  models:
    - name: my-video
      provider_model: gen4.5
    - name: runway/gen4_turbo
      provider_model: gen4_turbo
```

Video requires LiteLLM SpendLogs writes.
Startup fails when video is enabled without PostgreSQL, object storage, Runway credentials or synchronous spend settlement.

Video generation holds the quoted amount against every applicable budget when the job is created.
The hold is taken in PostgreSQL under per-budget locks, so parallel jobs cannot together exceed a budget.
A request whose hold does not fit is rejected with `insufficient_quota`.
The hold lasts until the job ends: a completed job turns it into spend, a failed or cancelled job frees it unless the provider charged for it (see Billing).
Chat requests do not see video holds yet, so chat and video together can still pass a budget.
Creating a video job counts as one request against the applicable RPM limits; TPM limits do not apply to video.
Personal user limits do not apply to team keys, matching normal AIR admission; with `litellm_db.personal_organization_id` set, they apply to every key its owner pays for and to no key of another organization ([LiteLLM DB](litellm-integration/litellm_db.md#personal-organization)).
A job records its payer when it is created; the owner's personal budget holds only the jobs its owner pays for, and a job whose key changed payer before its hold is refused. Jobs created before the payer was recorded are held against it too, and settle by the rules they were admitted under.

## Database migrations

Run `/app/migrate` before starting a release with video enabled.
The command reads `DATABASE_URL` and applies embedded SQL migrations through golang-migrate.
The migration command is included in the AIR container image.

```sh
DATABASE_URL="$VIDEO_DATABASE_URL" /app/migrate
```

Migration history is stored separately from LiteLLM in `air_schema_migrations`.
The first migration creates the video tables on an empty database.
For an existing installation it validates the tables and indexes before accepting the initial version.
Existing jobs, uploads and LiteLLM tables are preserved.
No manual baseline operation is required for a matching schema.

Run migrations as a deployment Job using the same image as the server.
The database secret must be ready before the Job starts.
The Job must complete before updating the server configuration or Deployment.
A failed migration must stop the rollout.

Repeated runs apply only pending migrations.
Concurrent migration commands are serialized by the migration driver.
The migration role requires temporary table access, schema creation privileges and ownership of existing video objects or equivalent privileges.

Server startup checks the recorded schema version without creating or altering tables.
Missing, dirty or incompatible migration history prevents video startup.
Resolve a failed migration before retrying the rollout.
Do not mark a version as applied without checking the database structure.
Application rollback does not run a database rollback.

## Billing

The organization price profile must define `output_cost_per_video_per_second` for every admitted video model.
The quote is fixed when the job is created.
Later price changes do not alter an active job.

For completed jobs, the worker writes SpendLogs after copying the result to owned storage.
For unfinished jobs, the worker saves any confirmed Runway charge and retries writing the SpendLog before releasing the hold.
Runway retains credits for input moderation failures (`SAFETY.INPUT.*`) and for tasks it cancels while running.
A job refused before submission is reported as `failed` at once and is never submitted; the worker then writes its SpendLog row, repeating only that write if it fails or AIR restarts.
Therefore a job can be cancelled only until Runway starts generating it.
`DELETE /v1/videos/{id}` reads the task first: once it has left Runway's queue the answer is 409 `generation_started`, and the job goes on and is billed as usual.
A completed job answers 409 `already_completed`; a cancelled or failed one answers 200 with its final status, so `DELETE` can be repeated.
When the task cannot be read the answer is 503 `provider_unavailable` and nothing is cancelled.
The worker reads the task again before sending the cancellation. If generation has started since the request was accepted, the job goes on although `DELETE` answered 200, so follow its status with `GET`.
If the task has already failed, the worker uses its final reported charge.
Runway determines the refund at cancellation time and its DELETE response contains no charge.
When the final charge cannot be confirmed, the job is cancelled with a status message and the client is not charged.
An unfinished job with a confirmed charge is billed at its quote and any other failed or cancelled job has zero spend. Both are recorded in one SpendLog row with status `failure`.
A finished video that cannot be downloaded or stored after all retries is not charged, although Runway keeps its credits; the job fails with `result_download_failed`, and its row says so in `error_message`.
The row of a charged job records the final Runway charge in USD in `metadata.provider_reported_cost`.

A failure row describes the error in `metadata.error_information`, as for text requests: `error_message`, `error_code` (an HTTP status) and `error_class`.
A job fails in the background and has no HTTP status of its own, so the status is derived from the failure:

| Failure                                                                    | `error_code` | `error_class`            |
| -------------------------------------------------------------------------- | ------------ | ------------------------ |
| Content refused by the provider, or an invalid input image                 | 400          | `BadRequestError`        |
| Budget exceeded                                                            | 402          | `InsufficientQuotaError` |
| Cancelled by the client                                                    | 499          | `ClientDisconnected`     |
| Internal error, or a finished video that could not be downloaded or stored | 500          | `InternalServerError`    |
| Any other provider failure, or an unknown submission outcome               | 502          | `APIConnectionError`     |

`error_message` is AIR's own wording, the same as for text requests: the provider's text and failure code are not copied into it.
For Runway, a `failureCode` with `SAFETY.` is refused content and `ASSET.INVALID` is an invalid input image.
A request refused before a job is created has no row.

## Security

Client supplied organization headers are ignored.
All job and upload reads use the authenticated organization identifier.

Uploads use HMAC signed URLs, strict size checks, SHA-256 validation and container signatures.
Provider artifacts require HTTPS and public network addresses.
Redirects receive the same network validation.
Artifact size is bounded before it is copied to object storage.
