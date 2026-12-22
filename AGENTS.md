# Prose

Put each sentence on its own source line in Markdown and Quarto prose.
Use blank lines to separate paragraphs.
Embed hyperlinks in the words of the sentence that the source supports.
When introducing an `eap_pl` function, link its name to its documentation in `eap_pl/reference/`.
When showing how a function works in the book, keep the example to the cases used in the chapter.
If `eap_pl` provides a version of the function, mention it and link to it just after the example.
Use a brief footnote for extra arguments or different defaults that readers need to reproduce the example.
Use straight quotation marks and apostrophes in the source and let the renderer supply typographic quotes.

# Polars functions

Write reusable table transformations to accept both `pl.DataFrame` and `pl.LazyFrame` and return the frame type of the primary table argument.
When a function takes several tables, accept either type for each and document which one determines the result.
Use Polars operations directly when they work on both types, and collect at the point where a calculation needs data in memory.
Keep a single chain of joins and filters lazy when possible.
When separate calculations reuse the same observations, collect their shared input once after narrowing it to the necessary rows and columns.

# Plotting

Prefer `plotnine_polars` for figures.
Use another plotting library when `plotnine_polars` cannot produce the intended figure.
