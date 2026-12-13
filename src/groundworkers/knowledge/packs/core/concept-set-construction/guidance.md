# Concept sets: building the expression

Use this only when building an OMOP concept set: an ATLAS/Circe expression whose items each carry `concept_id`, `include_descendants` and `is_excluded`. It is for a clinical idea, value set or cohort entry event. It does not apply to mapping one source code to one concept.

The set is the included items, with descendants where flagged, minus the excluded items, with descendants where flagged.

## The rule

Start from the standard concept that names the clinical idea and include its descendants. Exclude only branches you have looked at and can say are outside the idea.

- **Items are standard, valid concepts** in the domain the idea is recorded in. A source code is not an item; use its `Maps to` target. Leave mapped concepts off.
- **Include descendants by default.** That is how a concept set reaches every specific form of the idea.
- **Exclude only what you have inspected.** Before excluding a branch, look at it (`concept_descendants`) and give the reason in the rationale. An example is a past or history-of form when the idea is current disease.
- **If you have not checked a branch, keep it.** Do not drop descendants, or narrow the root, to avoid branches you have not looked at.
- **Cohort logic is not part of the set.** Visit types, time windows and counts belong to the cohort criteria.

## Coverage

Hierarchies are most complete for conditions and drugs. For procedures, measurements and observations, also search directly for concepts the root does not reach, and add them as items.

## Drugs

- Use standard Ingredient concepts with descendants. They reach every product containing the ingredient.
- For a drug class, list the member ingredients. A classification concept (ATC and others) is not an item, but it can be used to find the members.

## When the request names a vocabulary

Keep every item, and every member it resolves to, within that vocabulary's standard concepts.

## Keep the expression short

- No duplicate items.
- No item already reached by another included item with descendants.
- No exclusion that removes nothing.

## Sources

- Book of OHDSI, chapter 10 "Defining Cohorts":
  - Section 10.3: concept set expressions; the Exclude, Descendants and Mapped flags; the worked example of myocardial infarction with descendants, minus old myocardial infarction (Table 10.1).
  - Section 10.7.2: drug ingredients with descendants.
  - https://ohdsi.github.io/TheBookOfOhdsi/Cohorts.html
- Book of OHDSI, chapter 5 "Standardized Vocabularies": hierarchies are most complete for drugs and conditions; classification concepts are non-standard entry points to the hierarchy. https://ohdsi.github.io/TheBookOfOhdsi/StandardizedVocabularies.html
- OHDSI Technical Advisory Board, Concept Set Specification (draft): exclusions are processed after inclusions. https://ohdsi.github.io/TAB/Concept-Set-Specification.html
- OHDSI PhenotypeLibrary, "Validity checks for cohort definitions" (draft guidance): parsimonious expressions; no duplicate items; mapped concepts rarely needed; non-standard concepts need justification. https://github.com/OHDSI/PhenotypeLibrary/blob/main/vignettes/ValidityChecksForCohortDefinitions.Rmd
- G. Rao, "Why is phenotyping difficult in OHDSI? Blame the concept set expression and vocabulary", OHDSI Forums, 30 August 2025: descendants reached through the polyhierarchy can bring in unintended concepts; exclusions are the usual remedy. https://forums.ohdsi.org/t/why-is-phenotyping-difficult-in-ohdsi-blame-the-concept-set-expression-and-vocabulary/24228
