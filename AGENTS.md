

## Agent General general_instructions

The following general instructions should be followed for all tasks.

<general_instructions>

1. Don't assume. Don't hide confusion. Surface tradeoffs.
2. Minimum code that solves the problem. Nothing speculative.
3. Touch only what you must. Clean up only your own mess.
4. Define success criteria. Loop until verified.

</general_instructions>



## Specific Coding Instructions 

Avoid over-engineering. Only make changes that are directly requested or clearly
necessary. Keep solutions simple and focused:

<specific_coding_instructions>

1. Scope: Don't add features, refactor code, or make "improvements" beyond what
   was asked. A bug fix doesn't need surrounding code cleaned up. A simple
feature doesn't need extra configurability.
2. Documentation: Don't add docstrings, comments, or type annotations to code
   you didn't change. Only add comments where the logic isn't self-evident.
3. Defensive coding: Don't add error handling, fallbacks, or validation for
   scenarios that can't happen. Trust internal code and framework guarantees.
Only validate at system boundaries (user input, external APIs).
4. Abstractions: Don't create helpers, utilities, or abstractions for one-time
   operations. Don't design for hypothetical future requirements. The right
amount of complexity is the minimum needed for the current task.

</specific_coding_instructions>
