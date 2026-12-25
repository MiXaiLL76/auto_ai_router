# AGENTS.md — карта Auto AI Router

Auto AI Router — Go-шлюз для LLM API. Он принимает OpenAI Chat Completions, Responses и Anthropic Messages, выбирает учётные данные, преобразует запрос для провайдера, обрабатывает ретраи и потоки, рассчитывает стоимость и пишет spend-логи в PostgreSQL LiteLLM и Kafka.

Правила разработки, критерии ревью и требования к описанию PR находятся в [CONTRIBUTING.md](.github/CONTRIBUTING.md) и [шаблоне PR](.github/PULL_REQUEST_TEMPLATE.md). Этот файл служит картой кода и проверок. Обновляйте ссылки и описание при переносе точек входа или изменении маршрута запроса.

## Где начинать

| Путь                                                                                                  | Назначение                                                                                  |
| ----------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------- |
| [cmd/server](cmd/server/)                                                                             | Сборка зависимостей, запуск HTTP-сервера и фоновых задач, подключение видео и Yandex Search |
| [cmd/healthcheck](cmd/healthcheck/), [cmd/migrate](cmd/migrate/), [cmd/cycloreport](cmd/cycloreport/) | Docker healthcheck, миграции БД видео и отчёт по цикломатической сложности                  |
| [config.yaml.example](config.yaml.example), [internal/config](internal/config/)                       | Пример конфигурации, YAML-схема, значения по умолчанию и валидация                          |
| [docs](docs/), [docs/refs](docs/refs/), [zensical.toml](zensical.toml)                                | Документация, справка по форматам провайдеров и навигация сайта                             |
| [examples](examples/), [tests](tests/)                                                                | Примеры клиентов и Python e2e против запущенного роутера                                    |
| [clickhouse](clickhouse/)                                                                             | Начальная схема и миграции аналитики spend-логов                                            |
| [Makefile](Makefile), [.github/workflows](.github/workflows/)                                         | Локальные команды и проверки CI                                                             |

## Как проходит запрос

1. [cmd/server/main.go](cmd/server/main.go) загружает конфигурацию, собирает зависимости и подключает роутер. Здесь же запускается синхронизация конфигурации из БД.
2. [internal/router/router.go](internal/router/router.go) нормализует legacy-пути, проверяет HTTP-метод и выбирает обработчик. Здесь определены публичные маршруты, включая Chat Completions, Responses, Messages, модели, изображения и embeddings. Видео и Yandex Search подключаются отдельными обработчиками. Лимит активных запросов находится в [in_flight.go](internal/router/in_flight.go).
3. [proxy.go](internal/proxy/proxy.go) и [orchestrator.go](internal/proxy/orchestrator.go) обрабатывают аутентификацию, тело, выбор модели и credential, сборку исходящего запроса и попытки отправки. Проверяйте отдельно ветки прямого провайдера и proxy/AIR, если изменение затрагивает общий путь.
4. [internal/config/config.go](internal/config/config.go) определяет типы провайдеров. Для выбора формата запроса используйте `CredentialConfig.EffectiveProviderType()`, для определения маршрута через другой роутер — `IsProxyLike()`. [internal/converter](internal/converter/) содержит преобразования запросов, ответов и потоков, а [реестр Responses](internal/converter/responses/registry.go) подключает нативные конвертеры провайдеров.
5. [retry.go](internal/proxy/retry.go) и [resend.go](internal/proxy/resend.go) отвечают за повтор и fallback. [stream.go](internal/proxy/stream.go), [stream_simulated.go](internal/proxy/stream_simulated.go) и [response_writer.go](internal/proxy/response_writer.go) обрабатывают поток, итоговый ответ и момент его отправки клиенту. У Responses есть отдельные входы для [WebSocket](internal/proxy/proxy_websocket.go) и [compact](internal/proxy/proxy_compact.go).

## Карта критичных участков

| Изменение                                             | Куда смотреть                                                                                                                                                                                                                                                                                                           |
| ----------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Выбор credential, приоритеты, веса, rate limit и баны | [balancer](internal/balancer/), [ratelimit](internal/ratelimit/), [fail2ban](internal/fail2ban/), [banreader](internal/banreader/), [accountevents](internal/accountevents/)                                                                                                                                            |
| Классификация ошибок провайдера                       | [upstreamerror](internal/upstreamerror/), [retry.go](internal/proxy/retry.go), [httputil](internal/httputil/)                                                                                                                                                                                                           |
| Цена, резерв и фактическое списание                   | [models](internal/models/), [billing_price.go](internal/proxy/billing_price.go), [client_cost.go](internal/proxy/client_cost.go), [budget_enforcement.go](internal/proxy/budget_enforcement.go), [litellmdb/budget](internal/litellmdb/budget/)                                                                         |
| Usage и логи расходов                                 | [usage_contract.go](internal/proxy/usage_contract.go), [proxy_kafka_log.go](internal/proxy/proxy_kafka_log.go), [kafkalog](internal/kafkalog/), [litellmdb/spendlog](internal/litellmdb/spendlog/)                                                                                                                      |
| Доступ и конфигурация из БД                           | [proxy/organization_policy.go](internal/proxy/organization_policy.go), [models/organization_policy_store.go](internal/models/organization_policy_store.go), [model_catalog_override.go](internal/models/model_catalog_override.go), [air_config.go](internal/litellmdb/queries/air_config.go), [scope](internal/scope/) |
| Модерация и содержимое внешних запросов               | [proxy/moderation.go](internal/proxy/moderation.go), [moderation](internal/moderation/), [converterutil](internal/converter/converterutil/)                                                                                                                                                                             |
| Хранение Responses и совместимость ответов            | [responsestore](internal/responsestore/), [responsecompat](internal/responsecompat/), [response_compat.go](internal/proxy/response_compat.go)                                                                                                                                                                           |
| Наблюдаемость                                         | [monitoring](internal/monitoring/), [telemetry](internal/telemetry/), [logger](internal/logger/), [requestid](internal/requestid/)                                                                                                                                                                                      |

## Инварианты при правках

- При изменении `baseBody` в `orchestrator.go` используйте `setBaseBody`. Прямому маршруту требуется upstream-имя модели, proxy/AIR — исходный алиас.
- На общем пути выбирайте поля через [jsonscan](internal/jsonscan/). Переиспользуйте результаты для той же версии тела и обновляйте их после правки. Для JSON-фикстур с экранированными кодовыми точками следуйте соседним тестам с `realEscapes` и маркером `%u`.
- Счётчик round-robin продвигается при возврате кандидата. Проверяйте `TokenUsage` на `nil`. При изменении ретрая проверяйте очередность выбора, резервирования и отправки, а для потоков — поведение до и после отправки ответа клиенту.
- Для правок конвертеров сверяйте wire-формат с SDK провайдера и `docs/refs`. В тестах используйте реальные публичные точки входа, где это возможно. Начальные настройки тестового прокси есть в [test_helpers.go](internal/proxy/test_helpers.go).
- При добавлении настройки обновляйте схему, дефолты, валидацию, пример конфига и документацию. При добавлении колонки spend-события проверьте Kafka-схему и обе схемы ClickHouse: для установки с нуля и для миграции.

## Локальные проверки

Версию Go берите из [go.mod](go.mod), версии инструментов — из [Makefile](Makefile) и [CI](.github/workflows/lint.yml).

| Задача                            | Команда                                                                              |
| --------------------------------- | ------------------------------------------------------------------------------------ |
| Сборка                            | `go build ./...` или `make build`                                                    |
| Запуск                            | `./auto_ai_router -config config.yaml` после `make build`                            |
| Целевые тесты                     | Например, `go test ./internal/proxy/ ./internal/router/`                             |
| Полный набор Go-тестов            | `go test ./...`                                                                      |
| Проверка гонок                    | `make test-race`                                                                     |
| Форматирование, vet и pre-commit  | `make format`                                                                        |
| Проверка Markdown и прочих файлов | `pre-commit run --all-files`                                                         |
| Линт                              | `make lint`. Установка указанной версии через `make install-lint`                    |
| Покрытие                          | `make test-check-coverage` использует порог 80%. Порог CI задаёт `MIN_COVERAGE`      |
| Проверка зависимостей             | `make vuln`                                                                          |
| Локальный Kafka/ClickHouse        | `make kafka-up`                                                                      |
| E2E                               | `pytest tests/` против запущенного роутера с `ROUTER_BASE_URL` и `ROUTER_MASTER_KEY` |

Держите локальные конфиги, ключи и результаты прогонов вне коммита. Если тест падает, воспроизведите его на базовом коммите и запишите команду и фактический результат в PR. Учитывайте платформу и конфигурацию запуска.
