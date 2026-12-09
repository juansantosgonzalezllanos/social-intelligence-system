# GenAI layer: concepts and LLM stories

Sentiment tells you *how* customers feel. Word counts tell you *which words* they use. Neither tells you **what** they are talking about or **why** it is going well or badly. This layer closes that gap in three steps: machine learning groups the comments, an LLM gives the groups meaning, and the LLM writes a short story per period that a marketing team can read in a minute.

```mermaid
flowchart LR
    A[external comments] --> B[clean + mask<br/>remove brand name]
    B --> C[multilingual embeddings<br/>MiniLM, cached]
    C --> D[BERTopic<br/>UMAP + HDBSCAN + c-TF-IDF]
    D --> E[(concepts_review.csv<br/>draft names)]
    E --> F{{Task A · LLM<br/>name + category}}
    F --> G[period tables<br/>story_input.md]
    G --> H{{Task B · LLM<br/>story.md}}
    H --> I[word cloud + story slide]
```

## 1. Concepts (Python, no LLM)

- **Input:** external comments only (brand posts excluded), creator posts included by default; text without URLs, @mentions and hashtags; comments with fewer than three content words dropped.
- **Embeddings:** `paraphrase-multilingual-MiniLM-L12-v2` on the text **without the brand name**, so comments are grouped by what they say, not by whom they address. Cached per message.
- **Concepts:** BERTopic (UMAP, HDBSCAN, c-TF-IDF with KeyBERTInspired and MMR phrases) fitted once on the full history and merged down to `WORDCLOUDS_MAX_CONCEPTS` (100), minimum size `WORDCLOUDS_MIN_CONCEPT_SIZE` comments. In production the minimum is 100: 250 left 23% of comments unassigned and gave vaguer concepts. The sample uses 50: its 11k tweets cover unrelated public topics, and at 100 HDBSCAN merged most of them into one catch-all concept (3 concepts, the largest holding over 90% of comments); at 50 it finds about 30 topics and the largest holds under 10%.
- **New comments** join the nearest concept centre (cosine similarity ≥ 0.5) or stay unassigned. The unassigned share per month is printed as a drift signal; when it rises, refit with `FORCE_REFIT_CONCEPTS = True`.
- **Draft names** are built locally from the concept's phrases, plus a draft "Hidden (names)" category for groups of people tagging friends.

## 2. Task A: concept review (LLM)

The LLM reads `_review/concepts_review.csv`: per concept the top phrases, five masked examples, the content-type mix and the draft name. It fills three columns:

| Column | Rule |
|---|---|
| `label_en` | 2-4 English words about the subject, not the tone ("Late online deliveries", "Prices too high"); same name = merged |
| `category` | one of the active set (`WORDCLOUDS_CATEGORY_SET`). Retail, 14: product quality, range & design, price & promotions, stock, online orders & delivery, returns, stores & staff, website & app, customer service, gift cards & loyalty, brand perception, creator content, not operational, hidden (names). Sample: politics & government, environment & energy, education, sports, TV, music & events, technology, creator content, not operational, hidden (names) |
| `exclude_posts` | `yes` when announcement posts hold the group together; Python then drops the posts and moves the real comments to their nearest other concept |

The file is never overwritten. On a refit it is archived, and concepts whose centre matches a reviewed one (cosine ≥ 0.9) keep their reviewed name, so the review is done once, not every month. An optional `concept_splits.csv` splits a mixed concept with a regex rule (for example order waits vs restock waits inside a generic "waiting time" concept).

## 3. Story input (Python)

Per period and scope, `tables.py` writes:

- `concepts.csv`: each concept's comments, net sentiment, change vs the previous period and last year, masked examples.
- `story_input.md`: the key facts, the categories, and per concept **the comments the model scored positive and negative**: this is the "why". Every clearly negative concept with at least 10 comments is included, and customers' comments come before posts.
- "Comments about us": one base used everywhere (cloud subtitle, story, slide) = comments in operational concepts. Creator content is shown as context and counted apart; not-operational and hidden concepts are left out.

## 4. Task B: the story (LLM)

`_history/stories_todo.md` lists the periods with a new or changed `story_input.md`. For each, the LLM writes `story.md` in a fixed format:

```markdown
# What customers say about us · <period>

### What's going well
- 3-5 bullets: what customers praise and why.

### What's going badly
- 3-5 bullets: what customers complain about and why.

### The wider conversation
- 2-3 bullets: what the conversation as a whole is about.
```

The rules that make it trustworthy:

- **The why comes first, and only from the comments.** No guessing causes the comments do not state; if they do not say why, the story says so. Few or conflicting examples are marked as tentative.
- **No counts, scores or percentage changes in the text.** Figures decide what to include and in which order; the story describes size and direction in words. The one figure kept is the share of comments about the brand's operations.
- **Judge each example by what it says,** not by the sentiment group the model put it in (a polite complaint can be scored positive).
- **Bold only exact concept names,** so on the slide a bold term always matches an item in the word cloud.
- No personal data, no recommendations, about 250 words.

The full instructions the LLM follows are in [`src/wordclouds/llm_instructions.md`](../src/wordclouds/llm_instructions.md); the brand context paragraph at the top is the only part to adapt per brand.

### Illustrative story (made-up brand and content)

```markdown
# What customers say about us · Nov 2025

### What's going well
- **Christmas range**: the biggest topic and clearly positive; people call the decorations
  "so cute" and plan to buy them as small gifts.
- **Store atmosphere**: customers describe their local store as a favourite stop and ask
  for new stores in their towns.

### What's going badly
- **Late or missing orders**: the biggest complaint and growing; orders placed in early
  November had not arrived weeks later and emails went unanswered.
- **App coupons not working**: shoppers say the discount did not work at the till
  (tentative: few examples).

### The wider conversation
- About two thirds of comments are about us, mostly the Christmas range, store questions
  and online orders.
- Creators mainly tag the brand in gift hauls; their followers ask where to find the items.
```

## 5. The slide

`slide.py` builds `SIS_<period>_story.pptx`: the word cloud (size = comments, colour = net sentiment: green ≥ +0.25, red ≤ −0.05) with its key on the left, the three story sections on the right, font size fitted to the text. It is built on the next run after `story.md` appears, and rebuilt when `story.md` or `concepts.csv` changes.

## Tailored to the business

The method (embeddings, concepts, LLM review, stories) is general. Several choices on top of it were made for the production company's needs, a multi-market retailer whose marketing, social media and customer service teams read the output. They live in settings and text files, so another company adapts them rather than rewriting code:

| What | Tailored to | Where to change it |
|---|---|---|
| The 14 categories (`WORDCLOUDS_CATEGORY_SET = "retail"`) | a retailer's operations: products, range, price, stock, online orders, returns, stores and staff, app, service, loyalty, brand perception | `llm_instructions.md`, `CATEGORY_SETS` in `src/wordclouds/review.py` |
| The sample category set (`"sample"`) | the bundled public tweets, which are not about any brand: politics, environment and energy, education, sports, TV and music, technology | same files; the cloud and slide then say "comments on the shown topics" instead of "comments about us" |
| Brand context the LLM reads | what the brand sells, its markets and channels | first paragraph of `llm_instructions.md` |
| "Comments about us" | only operational concepts count; creator content and chat are kept apart | `tables.about_us()` |
| Story format | three sections, about 250 words, no figures, read by marketing and social media teams | Task B in `llm_instructions.md`, `SECTIONS` in `slide.py` |
| Concept granularity | up to 100 concepts over the full history, minimum 100 comments each in production (50 for the sample) | `WORDCLOUDS_*` in `config.py` |
| Rule-based splits | mixed concepts found in production (for example order waits vs restock waits) | `_review/concept_splits.csv` |
| Brand and stopwords | brand name, handles and market names removed before embedding | `BRAND_*` in `config.py`, `DROP_WORDS` in `text.py` |

On the sample data the retail categories do not fit: the texts are public tweets, so every concept would honestly be "Not operational" and the clouds would be empty. The repository therefore defaults to the sample category set, which is itself an example of adapting the LLM layer to the data. Set it to `"retail"` for brand comments.

## Why an interactive LLM session and not an API call

The LLM step runs in a Claude session with access to the output folder, not as an API call inside the pipeline. Every concept name and story is read by an analyst before it is shared, the pipeline needs no API key, and Python never writes `story.md`, so a run can never overwrite a reviewed story. The trade-off is one short manual step per month.

## Privacy

Everything the LLM reads has links, emails, phone numbers, order and reference codes and @handles masked (`text.mask_pii`). DMs stay in the analysis but are only shown masked.
