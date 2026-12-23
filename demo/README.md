# Demo: three saved trees

Real trees from the experiments of August 2026, so the viewer has something to show without building the engine or connecting a language model. All it needs is [Bun](https://bun.sh).

They are also [on the web](https://naromil.github.io/setree-rag/): `web/build.ts` records the viewer's answers for each tree, and `.github/workflows/pages.yml` publishes them.

From the repo root:

```sh
bun apps/server/src/index.ts --db demo/3-closest-child.db host
```

It opens in your browser. Go to **Tree** and click ▸ to open a level; click a row to see a node in full. The viewer only reads the file. To compare two trees, run a second one with `--port 8124`.

## What to look for

All three start from the same tree of 50 facts and get the same 30 new facts. Only the rule for where a new fact goes differs.

| File | Rule | Groups under the root | Groups holding a single fact, in the whole tree |
| --- | --- | --- | --- |
| `1-below-the-parent.db` | start a new branch if the best child is less similar to the fact than the parent is | 15 | 9 |
| `2-below-the-group.db` | start a new branch if the fact is less similar than the group's own cohesion | 20 | 12 |
| `3-closest-child.db` | always go to the most similar child, and let maintenance reshape the tree | 2 | 0 |

The first two rules scatter new facts into branches of their own, which summarize nothing. The third is the one the project kept. Its tree was saved after maintenance had run, the other two before, which is the point of that rule: inserting stays simple and `maintain` does the shaping.

![The second rule's tree beside the third's. In a row, a1 marks a group that holds a single fact, and the percentage is how faithful its summary is.](second-rule-and-third-rule.png)

## Ask a tree a question

This part needs the engine and the embedding model, but still no language model:

```sh
./scripts/fetch_all_minilm_l6_v2.sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release -j --target setr_engine

cp demo/3-closest-child.db kb.db    # the engine writes to the file it opens
printf '%s\n' '{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"retrieve","arguments":{"prompt":"How does she calm her nerves?","budget":450}}}' \
  | bun apps/server/src/index.ts --db kb.db | jq -r '.result.content[0].text'
```

The answer goes from the whole person down to the one branch that matters:

```text
[62] March 7th, an Astral Express crew member found in Six-Phased Ice, …
  [61] March 7th, rescued from space-drifting Six-Phased Ice by Himeko and Mr. Yang, …
    [56] March 7th keeps busy on March 7th to avoid obsessing over trivialities, …
      [75] The first step of her relaxation exercise is to grab a hold of the root cause of your anxiety.
      [81] She said making things hard for herself is fun.
```

(Shortened here.) With a budget of 900 it also returns the other steps of the exercise.

## Where the facts come from

They are short statements about March 7th, a character in the game *Honkai: Star Rail*, extracted by a language model from the game's dialogue; the game and its text belong to HoYoverse. No real person's data is in these files.
