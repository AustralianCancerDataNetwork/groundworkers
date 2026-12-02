# Diagnosis Role or Status

A source can describe one diagnosis using a presence field and a separate
role or status field. Confirm the relationship from the source dictionary or
the form's field dependencies.

When the source asserts the diagnosis and the role has a suitable standard
Condition Status concept, set `condition_status_concept_id` on the same
`CONDITION_OCCURRENCE` row. The diagnosis supplies `condition_concept_id`.
The role qualifies that row.

Read the role field using the source's own code meanings. When a role is
missing or has no faithful standard target, preserve the source evidence and
flag the status for review. Use the source's documented assertion policy to
decide whether the diagnosis itself applies.
