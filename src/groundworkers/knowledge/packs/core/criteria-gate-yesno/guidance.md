# Criteria Gates

A criteria gate asks whether the evidence supports asserting a specific clinical
concept. Look for labels phrased “meets criteria for …” or an equivalent question
about whether the criteria are met. Ordinary Yes/No items whose answers are
independently informative are outside this pattern. Use the source's declared
codes for confirming, non-confirming and unanswered responses.

An answer that confirms the criteria supports a record for the underlying
concept. Use its domain to choose the target table as described in
`domain-routing`.

For a non-confirming answer, first check whether a distinct standard concept
represents the negative finding documented by the source. If one applies, use
that concept. Otherwise emit no record. Never write a row with a generic “No”
in `value_as_concept_id` for a criteria gate. An unanswered item emits no record.
