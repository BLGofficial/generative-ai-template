# generative-ai-template v2.0

Работещ Python шаблон за продукционни GenAI приложения, независим от доставчика. Включва
маршрутизиране между модели, повторни опити, вериги от резервни (fallback) модели, кеширане,
ограничаване на честотата на заявките, бюджет за разходи, предпазни механизми (guardrails),
версионирани промптове, агент с инструменти и RAG. Всяка функционалност работи офлайн срещу
детерминистичен фалшив (fake) доставчик, така че тестовете и примерите не изискват API ключове.

v2.0 възстановява структурата на [HeyNina101/generative_ai_project](https://github.com/HeyNina101/generative_ai_project).
Онова хранилище е само скелет: всичките му `.py`, YAML, `Dockerfile` и `requirements.txt`
файлове са празни. v2.0 запазва имената на модулите и ги реализира.

## Какво прави това хранилище

Това е готова основа (шаблон) за приложения с големи езикови модели (LLM) на Python. Вместо
във всеки проект наново да пишете извикванията към API, повторните опити при грешка,
отчитането на разходите и защитата на данните, тук те вече са готови, тествани и лесни за
разширяване.

Какво получавате:

- **Един клиент за различни модели.** Един и същи код работи с Claude (Anthropic), OpenAI и
  локални модели (Ollama, vLLM, LM Studio). Моделът се избира с псевдоним (`smart`,
  `balanced`, `fast`, `gpt`, `local`), а не с промяна на кода.
- **Устойчивост.** Автоматични повторни опити, преминаване към резервен модел при отказ и
  ограничаване на честотата на заявките.
- **Контрол на разходите.** Всяко извикване се отчита в долари, а с `budget_usd` задавате таван.
- **Защита на данните.** Премахване на лични данни (имейли, телефони, банкови карти, IBAN,
  API ключове), откриване на prompt injection и валидиран структуриран (JSON) изход.
- **Агенти с инструменти.** Обикновена Python функция става инструмент с декоратора `@tool`,
  а моделът сам решава кога да я извика.
- **RAG: отговори по ваши документи.** Индексира папка с `.md`, `.txt` и `.rst` файлове и
  отговаря с посочени източници. Работи и офлайн, включително на български.
- **Версионирани промптове.** Промптовете са в YAML и всяко извикване записва коя версия е
  използвана.
- **Работи без API ключ.** Вграденият fake доставчик дава детерминистични отговори, така че
  можете да изпробвате всичко и да пускате тестове и CI без разходи.

## Инсталация

### Изисквания

- Python 3.12 или по-нов
- [uv](https://docs.astral.sh/uv/) (препоръчително) или `pip`
- API ключ само ако ще ползвате реален модел. За локални модели е нужен работещ Ollama или
  друг OpenAI-съвместим сървър.

### С uv (препоръчително)

```bash
git clone https://github.com/BLGofficial/generative-ai-template.git
cd generative-ai-template
uv sync                  # създава .venv и инсталира всички зависимости, вкл. двата SDK
uv run genai models      # проверка: показва наличните псевдоними на модели
```

### С pip

```bash
python3 -m venv .venv               # нужен е Python 3.12+
source .venv/bin/activate           # Windows: .venv\Scripts\activate
pip install -e ".[all]"             # или ".[anthropic]" / ".[openai]" само за единия доставчик
genai models
```

С pip командата е директно `genai`. С uv я пускайте като `uv run genai`.

### Достъп до моделите

Нужен е само за доставчиците, които ползвате:

```bash
ant auth login                      # Anthropic: вход през браузъра, без ключ
export ANTHROPIC_API_KEY=...        # или ключ за Anthropic
export OPENAI_API_KEY=...           # OpenAI
```

Файлът `.env` **не се зарежда автоматично**. Ако държите ключовете в него, копирайте
`.env.example` като `.env`, попълнете само ключовете, които ползвате, изтрийте празните
редове и го заредете в терминала:

```bash
cp .env.example .env
set -a; source .env; set +a
```

### Docker

```bash
docker build -t genai .
docker run --rm -e ANTHROPIC_API_KEY genai complete "Здравей" --model smart
```

## Бърз старт

```bash
uv sync                                  # Python 3.12+, инсталира dev зависимостите и двата SDK
uv run genai models                      # списък с псевдоними (* = по подразбиране)
uv run genai complete "hello" --model fake
uv run genai agent "What is 17% of 2340?" --model fake
uv run genai ingest docs/ && uv run genai ask "What is in scope?" --model fake
```

Реални доставчици: изпълнете `ant auth login` (или задайте `ANTHROPIC_API_KEY`) и/или
`OPENAI_API_KEY`, след което махнете `--model fake`. Псевдонимът по подразбиране `smart` е
`claude-opus-5-5`, с резервни `balanced` и после `fast`.

```python
import asyncio
from pydantic import BaseModel
from genai_template.client import build_client


class Verdict(BaseModel):
    label: str
    confidence: float


async def main() -> None:
    client = build_client()  # чете config/model_config.yaml
    # повторни опити + fallback + кеш + разходи
    r = await client.complete("Обясни RAG с едно изречение.")
    v = await client.structured(
        "Класифицирай: 'СПЕЧЕЛИ БЕЗПЛАТЕН КРУИЗ'", Verdict
    )  # валидиран изход, който сам се поправя
    async for chunk in client.stream("Напиши хайку за латентността."):
        print(chunk.text, end="")
    print(client.ledger.total_usd)


asyncio.run(main())
```

## Как да се използва

### Команден ред

| Команда | Какво прави |
| --- | --- |
| `genai models` | списък с псевдонимите на моделите (`*` = по подразбиране) |
| `genai complete "текст"` | едно извикване; `--stream` показва отговора, докато се генерира, `--system` задава системен промпт |
| `genai chat` | интерактивен чат, който помни разговора; изход с `exit` или Ctrl-D |
| `genai agent "задача"` | агент с вградените инструменти (калкулатор, часовник); `--max-steps` ограничава стъпките |
| `genai ingest <папка>` | индексира `.md`, `.txt` и `.rst` файловете в папката (по подразбиране в `data/embeddings/index.json`) |
| `genai ask "въпрос"` | отговаря по индекса и посочва източниците; `-k` задава броя използвани откъси |

Командите, които викат модел (`complete`, `chat`, `agent`, `ask`), приемат `--model <псевдоним>`.
Без него се ползва псевдонимът по подразбиране (`smart`). Глобалните опции `--config <път>` и
`--log-level DEBUG` се пишат преди командата.

```bash
uv run genai complete "Обясни какво е RAG в две изречения." --model smart --stream
uv run genai agent "Колко е 17% от 2340?" --model smart
uv run genai ingest docs/
uv run genai ask "Какво покрива v2.0?" --model smart
uv run genai --log-level DEBUG chat --model fake      # офлайн, без ключ
```

### Избор на модел

- За едно извикване: `--model <псевдоним>` в CLI или `model="<псевдоним>"` в Python.
- По подразбиране за всичко: `export GENAI_DEFAULT_MODEL=balanced`.
- Локален модел: стартирайте Ollama, изтеглете модел (`ollama pull llama3.2`) и ползвайте
  `--model local`. Името на модела се сменя в псевдонима `local` в `config/model_config.yaml`.
- Нов псевдоним: добавете запис под `models:` в `config/model_config.yaml`, с доставчик, модел,
  резервни модели и цени.

### Python API

Основните извиквания (`complete`, `structured`, `stream`) са в примера в „Бърз старт“. По-долу
са останалите градивни блокове. Всички примери вървят в `async` функция, с
`client = build_client()`.

**Промпт шаблони** от `config/prompt_templates.yaml`:

```python
from genai_template.prompt_engineering.templates import load_templates, render

templates = load_templates("config/prompt_templates.yaml")
prompt = render(templates["summarize"], text=article, max_words=60)
r = await client.complete_prompt(prompt)  # в лога: prompt: summarize@1
```

**Чат, който помни разговора:**

```python
from genai_template.pipelines.chat import ChatSession, chat_turn

session = ChatSession(system="Отговаряй кратко.")
session, r = await chat_turn(client, session, "Казвам се Мария.")
session, r = await chat_turn(client, session, "Как се казвам?")
print(r.text)
```

**Агент със собствен инструмент.** Схемата на инструмента се генерира от анотациите на
типовете, а описанието от docstring-а:

```python
import asyncio
from typing import Annotated

from pydantic import Field

from genai_template.agents.loop import run_agent
from genai_template.agents.tools import tool
from genai_template.skills import default_tools


@tool
def word_count(text: Annotated[str, Field(description="Текстът за преброяване")]) -> int:
    """Брои думите в текст."""
    return len(text.split())


async def approve(call):  # по желание: човек одобрява всяко извикване
    reply = await asyncio.to_thread(input, f"Да изпълня ли {call.name}{call.arguments}? [y/N] ")
    return reply.strip().lower() == "y"


result = await run_agent(
    client, "Колко думи има в „едно две три“?", [word_count, *default_tools()], approve=approve
)
print(result.status, result.answer)
```

**RAG по ваши документи:**

```python
from genai_template.pipelines.rag import answer, ingest
from genai_template.retrieval.embeddings import hashing_embedder
from genai_template.retrieval.loaders import load_documents
from genai_template.retrieval.vector_store import load_index, save_index

embed = hashing_embedder()  # офлайн; за търсене по смисъл: make_openai_embedder()
index = await ingest(load_documents("docs/"), embed)
save_index(index, "data/embeddings/index.json")  # по-късно: load_index(...)

result = await answer(client, index, embed, "Какво покрива v2.0?")
print(result.text)
for hit in result.sources:
    print(hit.chunk.source, round(hit.score, 2))
```

Индексът трябва да се търси със същия embedder, с който е създаден.

**Разходи, бюджет и грешки:**

```python
from genai_template.handlers.errors import BudgetExceededError, GenAIError

try:
    r = await client.complete("...")
except BudgetExceededError:
    ...  # достигнат е таванът runtime.budget_usd
except GenAIError as e:  # всички грешки на шаблона наследяват GenAIError
    print("грешка:", e)

print(f"{client.ledger.total_usd:.4f} USD")
```

### Използване като основа за ваш проект

1. Направете fork или копие на хранилището.
2. Добавете свои инструменти в `src/genai_template/skills/` с `@tool` и ги включете в
   `default_tools()`.
3. Пишете промптовете в `config/prompt_templates.yaml` и увеличавайте `version` при всяка
   промяна на текста.
4. Настройте моделите, цените и лимитите в `config/model_config.yaml`.
5. Нова обща логика (метрики, одит и т.н.) добавяйте като нов middleware
   `Provider -> Provider` в `client.build_client`, а не чрез наследяване.
6. Тествайте офлайн с `make_fake_provider` и пускайте проверките от „Разработка“.

## Архитектура

```
LLMClient.complete(prompt, model="smart")
  └─ рутер: псевдоним -> [smart, balanced, fast]      верига от резервни модели (llm/router.py)
      └─ за всеки доставчик, от външния слой навътре:
         logging -> guardrails -> cost/budget -> cache -> rate limit -> retry -> SDK адаптер
```

- **Доставчикът (Provider)** е запис от две асинхронни функции (`complete`, `stream`).
  **Междинният слой (middleware)** е функция `Provider -> Provider`. Всяка общосистемна грижа е
  отделна композируема функция, която се тества самостоятелно.
- Кешът е *вътре* в слоя за разходи (попаденията в кеша никога не се таксуват) и *извън*
  ограничителя на честотата (попаденията не харчат квота). Той обединява едновременни еднакви
  заявки в едно извикване (single-flight) и никога не пази отрязани или отказани отговори.
- Повторните опити изчакват експоненциално нарастващо време със случаен елемент (jitter) и
  спазват `retry-after`. Вградените повторни опити на SDK-тата са изключени, за да не се
  умножават опитите. Преминаването към резервен модел става само при грешки на доставчика.
  Грешките от guardrails, бюджет и валидация биха се повторили навсякъде.
- При стрийминг повторен опит или преминаване към резервен модел е възможно само преди първия
  фрагмент. След това повторението би дублирало текст.

| v1 модул (празен) | v2 реализация |
| --- | --- |
| `llm/` | неутрални схеми; адаптери за Anthropic, OpenAI (и съвместими) и fake; рутер по псевдоними |
| `fallback/` | `RetryPolicy`, `with_retry`, `complete_with_fallback`, `stream_with_fallback` |
| `handlers/` | типизирана йерархия от грешки и класификатор на SDK изключения (`retryable`, `retry_after`) |
| `guardrails/` | премахване на лични данни (с проверка по Luhn/mod-97), JSON/схема валидация, детектор на prompt injection |
| `prompt_engineering/` | версионирани YAML шаблони (стриктно попълване), few-shot, вериги |
| `agents/` | декоратор `@tool` (схема от анотациите на типовете), агентен цикъл с одобрение, планиращ/изпълняващ агент |
| `skills/` | безопасен калкулатор чрез AST (защитен от DoS), UTC часовник |
| `retrieval/` | разделяне на текст по изречения, офлайн hashing embedder, векторен индекс, зареждане на документи, OpenAI embedder |
| `memory/` | прозорец с бюджет от токени, който никога не откъсва резултат от извикването на инструмент; дългосрочна векторна памет |
| `pipelines/` | неизменими чат сесии; RAG с контекст в `<document>` тагове и цитиране на източници |
| `utils/` | TTL/LRU кеш, token bucket ограничител, регистър на разходите, оценка на токени, JSON логване с филтър за лични данни |
| `vision_audio/` | заглушки, които хвърлят `NotImplementedError` (планирани за v2.1) |

## Бележки за доставчиците

- **Anthropic** (`anthropic>=2.18`): модел по подразбиране `claude-opus-5-5` с изрично зададен
  `effort`. `temperature` никога не се изпраща, защото текущото API го отхвърля. Отговорите на
  асистента се изпращат обратно с оригиналните им блокове съдържание, така че блоковете с
  разсъждения (thinking) се запазват при многостъпкова работа с инструменти. Резервният механизъм
  на сървъра при отказ (`fallbacks="default"`) е включен за моделите, които го поддържат.
  Изключва се с `server_fallbacks: false`.
- **OpenAI**: нарочно използва Chat Completions, за да може същият адаптер да обслужва Ollama,
  vLLM, LM Studio и OpenRouter чрез `base_url` (вижте доставчика `local` в конфигурацията).
- Отчитането на токените е уеднаквено: при всички доставчици `input_tokens` не включва токените,
  прочетени от кеша, така че разходите са сравними.

## Конфигурация

`config/model_config.yaml` съдържа доставчиците, псевдонимите с техните резервни модели и цени,
както и политиките по време на работа (повторни опити, кеш, ограничения на честотата, guardrails,
`budget_usd`, `log_content`). Местоположението на файла се променя с `GENAI_CONFIG_DIR`, а
псевдонимът по подразбиране с `GENAI_DEFAULT_MODEL`. Ако не бъде намерена конфигурация,
клиентът минава към офлайн режим само с fake доставчика.

`config/prompt_templates.yaml` съдържа версионираните промптове. Всяко извикване от шаблон
записва в лога `prompt: name@version`, така че всеки резултат може да се проследи до точната
формулировка, която го е произвела. Промптовете и отговорите не се логват, освен ако не е
зададено `log_content: true`.

## Разработка

```bash
uv run ruff check . && uv run ruff format --check . && uv run mypy src && uv run pytest -q
uv run pytest -m live          # реални API; изисква ANTHROPIC_API_KEY; струва пари
docker build -t genai . && docker run --rm genai models
```

Примерите в `examples/` работят офлайн. Задайте `GENAI_MODEL=smart`, за да използвате Claude.

## Пътна карта (извън v2.0)

- Рамка за оценяване (набори от данни, оценители, проверка за регресии в CI)
- MCP клиент за външни сървъри с инструменти; сървърни инструменти на Anthropic (уеб търсене, изпълнение на код)
- Мултимодално съдържание (изображения, PDF, аудио)
- pgvector / Qdrant зад същите сигнатури `add` / `search`
- Проследяване с OpenTelemetry

## Лиценз

Apache-2.0. Вижте `LICENSE` и `NOTICE`.
