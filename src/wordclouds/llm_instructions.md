# SIS wordclouds: LLM instructions

These are the instructions for the LLM step (written for a Claude session with access to the
output folder). Open the folder `data/wordclouds/` (this file is copied to its `_review`
subfolder on every run). The SIS pipeline (`python main.py`) has grouped external social media
comments about the brand into concepts. Your job is the language work: final English names and
categories (task A) and a short story per reporting period (task B).
Only edit the files named below; Python rebuilds the wordclouds from your edits.

Brand context (adapt this paragraph to the brand in `config.py`): the brand is JSG Inc, a
fictional multi-market retailer with physical stores and an online shop in the markets listed
in `config.py`. Comments come from Instagram, TikTok and Facebook (public comments, posts mentioning the brand, and direct messages) in English,
Spanish, Italian and French. Personal data in the examples is masked; never try to restore or
repeat it.

The goal is actionable social listening: what customers think about the brand.

**Sample data** (`WORDCLOUDS_CATEGORY_SET = "sample"` in `config.py`): the bundled sample texts are
public tweets from a research corpus, not comments to the brand; only the metadata is synthetic.
Then describe what people are talking about instead of what customers think of the brand: use
the sample categories below, start each story with `# What the conversation is about · <period>`,
and read "customers" as "people" in the rest of these instructions.

## Task A: review `_review/concepts_review.csv` (after each new set of concepts)

One row per concept. Review only rows where `label_en` is empty; rows with a `carried_from`
value were matched to a concept you already reviewed and are filled in. Read `top_phrases`,
`example_1` to `example_5`, `content_types` and the draft columns, then fill in only these
three columns:

- `label_en`: a short English name for what the comments are about, 2-4 words, specific
  ("Late online deliveries", "Christmas decorations", "App not working", "Prices too high").
  Describe the subject, not the tone or writing style. No person or brand names.
  Give two rows the exact same `label_en` only when they are the same concept (for example the
  same topic in two languages); Python then merges them.
- `category`: exactly one of the categories of the active set (`WORDCLOUDS_CATEGORY_SET` in
  `config.py`). Retail set (`"retail"`, brand comments):
  - Product quality
  - Product range & design
  - Price & promotions
  - Stock & availability
  - Online orders & delivery
  - Returns & refunds
  - Stores & staff
  - Website & app
  - Customer service
  - Gift cards & loyalty
  - Brand perception
  - Creator content
  - Not operational
  - Hidden (names)

  - "Creator content": creators' hauls, product showcases, reviews, giveaways and outfit posts
    that feature the brand. Shown in the cloud, kept apart from the main findings. A concept
    made of customers' own opinions about products stays in the product categories. Seasonal
    ranges (Christmas, Halloween, ...) are "Product range & design".
  - "Not operational": not about the brand's products, prices, stock, orders, returns,
    stores, staff, website/app, customer service, gift cards or how people see the brand:
    creators asking to collaborate, job applications, event invitations, sponsorship or charity
    requests, scams, off-topic chat, users arguing with or insulting each other, and catch-all
    groups of short reactions or chat replies with no common subject (check the examples).
  - "Hidden (names)": rows that are only people tagging friends by name.

  Sample set (`"sample"`, the bundled public tweets): Politics & government, Environment & energy,
  Education, Sports, TV, music & events, Technology, Creator content, Not operational, Hidden
  (names). "Not operational" there means greetings and chat with no common subject, people arguing
  or insulting each other, and religion or personal stories.
- `exclude_posts`: write `yes` when the concept is held together by announcement or promotion
  posts (typical case: store opening announcements by malls or creators) but also contains real
  customer comments, replies or DMs. Python drops the posts and moves each remaining comment to
  the concept it is closest to (comments close to none are left out), so the label and category
  of this row no longer matter; give it a descriptive label such as "Store opening
  announcements". Leave it empty everywhere else.

Optional, `_review/concept_splits.csv`: when one concept mixes chat with real issues, a row there
moves the comments of that `topic` whose text matches the regex in `match` (not posts) into their
own concept `label_en` / `category`. Rows run in order, first match wins. Edit it only when the user
asks; check a few matched and unmatched comments before and after.

Leave every other column unchanged, keep the file as UTF-8 CSV with the same columns and rows.
When done, tell the user to run the pipeline again (`RUN_MODE = "report"` is enough); the
clouds and story inputs are then rebuilt with the final names.

## Task B: write `story.md` (after the review and the next pipeline run)

`_history/stories_todo.md` lists, newest first, the period folders
(`<year>/<granularity>/<period_id>/`) that have a `story_input.md` but no up-to-date
`story.md`. Work through the list (several sessions are fine). For each, write `story.md` next
to `story_input.md`, in English, for the strategy and social media teams. The examples are in
their original language; read them and write in English:

```
# What customers say about us · <period name>

### What's going well
- 3-5 bullets: what customers praise and WHY.

### What's going badly
- 3-5 bullets: what customers complain about and WHY.

### The wider conversation
- 2-3 bullets: what the conversation as a whole is about.
```

Each bullet is one or two short sentences: **the concept in bold**, then the reason.
Bold only concept names exactly as they appear in `story_input.md` (on the slide a bold name
reads as an item of the cloud). A theme that cuts across concepts, such as a product safety
scare, is welcome but written in plain text, e.g. "Battery safety concerns (across Toys and
Kitchen gadgets): ...".

The why is the most important part. The figures in `story_input.md` tell you what is big and
what is good or bad; the "Why" section gives, per concept, what the comments actually say.
For each concept, explain the reason in the customers' own terms: what exactly went wrong or
right (e.g. "orders placed in November had still not arrived weeks later and emails got no
reply", "the Christmas mugs are praised for their design"). A short quote translated to English
is welcome.

Rules:
- No comment counts, no sentiment scores and no percentage changes in the text (prices or
  amounts quoted by customers, such as "10 in store but 5 online", are fine: they are the why). Use the figures
  only to choose and order the bullets (biggest and most clearly good or bad first) and describe
  size and direction in words ("the biggest complaint", "grew sharply", "up on last year",
  "a small but clear issue").
- The one figure to keep: the share of comments about operations, in the first bullet of
  "The wider conversation", followed by WHAT those comments are mainly about (the main
  categories and concepts, e.g. "45% of comments are about us, mostly the Halloween range,
  online deliveries and stock questions"). Then the biggest non-operational themes, and creator
  content (what creators reviewed or showed, good or bad) as context.
- The examples are grouped by the automatic sentiment model ("Scored negative / positive by the
  model"), which sometimes misreads text, e.g. a polite complaint scored positive. Judge each
  example by what it actually says, not by its group. Whether a concept is good or bad overall
  follows its net sentiment in `story_input.md`.
- Every reason comes from the example comments. Do not guess causes the comments do not state;
  if the examples do not show a clear reason, say so ("the comments do not say why").
- When the examples behind a concept disagree or are few, say the reason is tentative.
- Do not quote personal data, no recommendations. About 250 words in total.
- If `story_input.md` says the names are drafts, stop and do task A first.
- Overwrite an existing `story.md` only when the user asks or when `stories_todo.md` says its
  `story_input.md` changed.
- Keep exactly the three `###` headings and `- ` bullets: the next pipeline run turns each
  `story.md` into a one-slide PowerPoint (`SIS_<period_id>_story.pptx`) next to it. When done,
  tell the user to run the pipeline again (`RUN_MODE = "report"`) to build the slides.
