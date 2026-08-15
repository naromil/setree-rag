Extract [number] core atomic facts from [document] as a list of single-sentence assertions about [subject].

Rules:

- one fact per assertion.
- each must be a self-contained truth claim that stands alone without surrounding context.
- keep each under 30 words.
- preserve names and time verbatim, but don't keep too specific numbers unless they are important.
- when a fact belongs to a clear category, start it with that category as a single lowercase word plus ": " (e.g. "personality: ", "preference: ", "habit: "); at most one label per fact, the simplest common word for the category, and no label when no category is clear or just a fact.
- never merge multiple facts into one sentence.
- never add inference.
