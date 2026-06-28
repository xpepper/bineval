# A worked example: bineval evaluates an explanation of its own paper

This is a real, end-to-end run of `bineval` — and a fun bit of dogfooding. We took a
general-purpose *"explain this concept"* prompt one of us actually uses with chat models,
had an LLM produce an explanation of the very BINEVAL paper this tool implements, and then
ran `bineval` over that explanation.

Two things fell out of it, both straight from the paper:

1. A **conditional question misfired** — a known BINEVAL nuance (§3.1) — producing one
   honest false negative in the report.
2. When we split the single holistic *accuracy* check into a handful of **targeted**
   ones, the targeted checks caught a subtle numeric error the holistic check waved
   through — live-reproducing the paper's Figure 4 finding that decomposition catches
   what holistic scoring misses.

All commands below were run with `--provider deepseek --model deepseek-chat`. The input files
they reference (`task.txt`, `output.txt`, `source.txt`, `q.json`, `q_accuracy.json`) live in
[`examples/paper-explanation/`](examples/paper-explanation/) — `cd` there to reproduce.

## The prompt

This is the task we asked the model to satisfy — a personal, reusable "explain anything"
prompt, used verbatim as the `--task` for question generation:

```
Please explain the concept, topic, or content in clear, accessible language. Break down
complex ideas into understandable parts, provide relevant examples, and structure your
explanation logically from basic to more advanced concepts. Use familiar metaphors,
analogies, or other techniques to make the explanation engaging and easy to understand.
Be relatively concise, and assume a level of familiarity appropriate with everything you
know about me.
If nothing has been provided, ask what they'd like you to explain.
```

Note the last line — *"If nothing has been provided, ask…"*. It becomes relevant in Step 2.

## The output we evaluated

We pointed that prompt at the BINEVAL paper and let the model write its explanation. This
~1000-word text is the **candidate output** `bineval` scores.

<details>
<summary>Show the full explanation that was evaluated</summary>

> Let me read the paper you're looking at.
>
> Here's a breakdown of this paper:
>
> **The Core Problem**
>
> When an LLM generates text — a summary, a chatbot response, an answer to an instruction —
> how do you know if it's good? This is surprisingly hard. Human evaluation is slow and
> expensive. Traditional automated metrics like ROUGE or BLEU just count word overlap and
> miss actual meaning. And the newer approach of using another LLM as a judge (the
> "LLM-as-Judge" paradigm) tends to spit out a single opaque number — say, "4 out of 5" —
> with no way to understand why.
>
> That single score is particularly useless when you're trying to improve things. If a
> summary scores a 3, is the problem factual errors? Awkward phrasing? Missing key details?
> You can't tell.
>
> **The Key Insight: Ask Small Questions Instead of Demanding Big Judgments**
>
> BINEVAL's premise is intuitive: instead of asking a model "Rate this summary from 1 to 5,"
> break evaluation into many small, concrete yes/no questions. Think of it like a checklist
> rather than a gut feeling.
>
> For example, to evaluate a news summary's factual consistency, instead of one vague
> prompt, you'd ask:
>
> - "Are all named entities accurately represented?" (yes/no)
> - "Is it free of fabricated information?" (yes/no)
> - "Are numerical claims consistent with the source?" (yes/no)
> - …and so on
>
> Then you just count: if 5 out of 7 checks pass, the score is 5/7. Simple, transparent,
> and — crucially — debuggable. You can see exactly which question failed and what went
> wrong.
>
> **How It Works (Three Steps)**
>
> 1. **Generate the checklist.** Given any task (summarization, dialogue,
>    instruction-following), a meta-prompt automatically decomposes evaluation criteria into
>    yes/no questions. The same meta-prompt works across tasks — only the task description
>    changes.
> 2. **Answer and score.** An LLM independently answers each question for a given output,
>    with a brief explanation. Answers aggregate into per-dimension scores (coherence,
>    fluency, etc.) and an overall score.
> 3. **Use the feedback to improve.** This is the clever part. Because failures are now
>    pinpointed ("Q3 failed: fabricated URL"), the system can extract specific "lessons" and
>    automatically rewrite prompts to fix those issues. This works both for improving the
>    evaluator itself and for improving the generator being evaluated.
>
> **Why It Works Better**
>
> The paper gives a great concrete example. A summary of a news article about a US-Russia
> military jet encounter contains three subtle factual errors: it misattributes what the
> Pentagon said, includes a fabricated URL, and conflates two parties' accounts. Both
> G-Eval and UniEval give it a perfect 5/5 for consistency — the text sounds right.
> **BINEVAL catches 4 of the 7 specific claims are wrong and scores it 1.57 out of 5**,
> close to the human rating of 2.0.
>
> The authors identify three reasons decomposition helps:
>
> - **Complexity reduction** — answering "Is this specific entity correct?" is easier than
>   the holistic judgment "Rate factual consistency 1–5"
> - **Variance reduction** — averaging many weakly correlated binary checks is statistically
>   more reliable than one noisy judgment
> - **Better failure coverage** — you're forced to explicitly enumerate what could go wrong,
>   catching disjoint failure modes
>
> **Where It Doesn't Work**
>
> The paper is refreshingly honest about limitations. Relevance is the dimension where
> BINEVAL struggles — because human judgments of relevance are inherently holistic ("did it
> capture the gist?"), decomposing into strict sub-checks can make the evaluator too harsh.
> In one experiment, adding stricter relevance checks actually made correlation with human
> scores worse.
>
> Similarly, for computational constraints (like "write exactly 3 paragraphs with 5
> sentences each"), the system correctly diagnoses the problem but can't fix it via prompt
> updates — because the underlying model simply can't count reliably. Instructions like
> "maintain a running counter" don't give the model a new ability. And piling on such
> unactionable advice eventually causes "prompt bloat" that degrades even things that were
> working.
>
> **The Takeaway**
>
> BINEVAL is essentially applying the software engineering principle of unit testing to LLM
> evaluation. Instead of one integration test ("does the whole thing work?"), break it into
> many small, targeted checks. Each check is easy to write, easy to verify, easy to debug,
> and the aggregate signal is more reliable than any single judgment. The same feedback loop
> can then drive iterative improvement — a practical bridge between evaluation and
> optimization.

</details>

The highlighted sentence — *"BINEVAL catches 4 of the 7 specific claims are wrong and scores
it 1.57 out of 5"* — is the subtle error we'll come back to in Step 3.

## Step 1: generate the checklist

We turned the prompt into a binary checklist across six dimensions:

```bash
bineval gen-questions --task task.txt -o q.json \
  --dimensions clarity,structure,examples,engagement,conciseness,accuracy \
  --provider deepseek --model deepseek-chat
```

This produced **9 atomic yes/no questions**:

| # | Dimension | Question |
| - | --------- | -------- |
| q1 | clarity | Is the language used in the explanation clear and easy to understand? |
| q2 | clarity | Are complex ideas broken down into smaller, understandable parts? |
| q3 | structure | Is the explanation logically structured, progressing from basic to advanced concepts? |
| q4 | examples | Are relevant examples provided to illustrate the concepts? |
| q5 | engagement | Are familiar metaphors, analogies, or other techniques used to make the explanation engaging? |
| q6 | conciseness | Is the explanation relatively concise, avoiding unnecessary detail? |
| q7 | clarity | Does the explanation assume an appropriate level of familiarity with the audience's knowledge? |
| q8 | structure | If no topic is provided, does the output ask what the user would like explained? |
| q9 | accuracy | Is all information presented factually accurate? |

Note **q8** — generated directly from the prompt's *"if nothing has been provided, ask"*
clause. It's a *conditional* question, and it's about to misfire.

## Step 2: evaluate

We scored the explanation against the checklist, using a plain-language summary of the
paper's facts (`source.txt`) as the evaluation source so the *accuracy* dimension has
ground truth to check against:

```bash
bineval eval --input source.txt --output output.txt --questions q.json \
  --scale 1 5 --result-out result.json --provider deepseek --model deepseek-chat
```

The breakdown:

```
Overall score: 0.889  (rescaled: 4.56)
  clarity: 1.000 (3 q)
  structure: 0.500 (2 q)
  examples: 1.000 (1 q)
  engagement: 1.000 (1 q)
  conciseness: 1.000 (1 q)
  accuracy: 1.000 (1 q)
Failing checks (1):
  - (structure) If no topic is provided, does the output ask what the user would like
    explained? -> The output immediately starts explaining the paper without first asking
    what the user would like explained.
```

A solid **4.56 / 5**, and the report tells you exactly what dragged *structure* down to 0.5:
question **q8**.

### The one failing check is a false negative — and that's the point

Look closely at q8: *"**If no topic is provided**, does the output ask…?"* A topic *was*
provided — the paper. The conditional's premise is false, so the question shouldn't apply;
marking it failed is a **false negative**.

This isn't a flaw in the explanation, it's a known BINEVAL nuance: conditional questions can
misfire when the answerer treats the consequent without checking the antecedent (§3.1). And
this is exactly where the per-question transparency pays off — instead of an unexplained
`structure: 3.0`, you get the failing question *and* its reasoning, and can see in one glance
that the check doesn't apply. A holistic "rate the structure 1–5" gives you no such handle.

## Step 3: decomposition catches what holistic scoring misses

Here's the dogfooding punchline. In Step 2, the single holistic accuracy question (q9)
**passed**, satisfied, with the explanation:

> The candidate output accurately reflects the paper's problem, method, example, reasons for
> decomposition, and limitations as described in the source facts.

But the explanation *does* contain a real error. It says:

> BINEVAL catches **4 of the 7** specific claims are wrong and **scores it 1.57 out of 5**

Per the paper, those are two different numbers conflated into one: BINEVAL catches **4 of 7
errors**, but the **1.57** score comes from the summary answering **3 of 7 questions "yes"**
(3/7 ≈ 0.43 → rescaled to 1.57). The explanation reads as if "4 of 7" produced the 1.57. One
holistic accuracy question sailed right past it.

So we did what the paper says to do: **decompose**. We wrote four targeted accuracy questions
(`q_accuracy.json`), each pinning down one specific numeric or factual claim, and re-ran:

```bash
bineval eval --input source.txt --output output.txt --questions q_accuracy.json \
  --provider deepseek --model deepseek-chat
```

| # | Targeted accuracy question |
| - | -------------------------- |
| a1 | Does the explanation correctly state that the 1.57 score comes from the summary answering 3 of the 7 binary questions "yes"? |
| a2 | Are all numerical claims (counts of errors, questions, and the score) stated consistently with the source, without conflating different numbers? |
| a3 | Is the claim that the example summary contains three distinct factual errors consistent with the source? |
| a4 | Does the explanation correctly describe the three specific error types (misattribution to the Pentagon, a fabricated URL, conflating two parties' accounts)? |

Result:

```
Overall score: 0.750
  accuracy: 0.750 (4 q)
Failing checks (1):
  - (accuracy) Is the claim that the example summary contains three distinct factual errors
    consistent with the source? -> The source states the summary contains three subtle
    factual errors (misattributes what the Pentagon said, a fabricated dailycaller URL, and
    conflates the two parties' accounts), but the candidate output says BINEVAL catches 4 of
    the 7 specific claims are wrong, which conflates the number of errors with the number of
    failed questions.
```

| Approach | accuracy questions | accuracy score | Caught the conflation? |
| -------- | :----------------: | :------------: | :--------------------: |
| Holistic (Step 2) | 1 | 1.000 | No |
| Decomposed (Step 3) | 4 | 0.750 | **Yes** — pinpointed exactly |

This is the paper's **complexity-reduction** thesis (Figure 4) reproduced on our own
meta-example: a single holistic judgment ("is this accurate?") is hard and lets a subtle
error slide, while several narrow checks ("is *this specific number* right?") are each easy to
answer correctly — and together they pin down precisely what's wrong and why.

## Takeaways

- **Scores are interpretable and debuggable.** 4.56/5 isn't an opaque verdict — every point
  is attributable to a specific yes/no check with a written explanation. You can see what
  passed, what failed, and why.
- **Conditional questions can misfire.** q8's "if no topic is provided" fired even though a
  topic was provided — a false negative. Because the failure is shown per-question with its
  reasoning, the misfire is obvious rather than buried in a dimension score.
- **More targeted questions per dimension catch subtler errors.** One holistic accuracy
  question passed the explanation; four narrow ones caught a real numeric conflation and
  named it exactly. Decomposition is the whole point.
- **The tool demonstrated its own thesis.** Asked to evaluate an explanation of the BINEVAL
  paper, `bineval` reproduced the paper's central Figure 4 result — decomposition catches what
  holistic scoring misses — on the spot.
