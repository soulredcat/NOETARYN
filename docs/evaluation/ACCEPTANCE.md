# Usability acceptance of the chat

ADR-041 requires Phase 1 to end in an AI that can be used: it answers questions correctly from what it knows, follows the conversation, says when it does not know, and answers from knowledge added after training without retraining. The plan's first goal, `g-chat` ("a chat that can really be used"), states the same as four criteria. These tests measure them. They are fixed here before the chat is built (task `t-acceptance`), and the gate `gate-chat-acceptance` of the plan runs them for task `t-chat`. CodingFlowNode gates replace the independent evaluator (`dec-cfn-gates`). Changing a criterion, the exam or the seed rule after a candidate is scored needs a decision record and the owner's approval (M8).

## The criteria of the goal

| Criterion of `g-chat` | Measured by |
|---|---|
| Holds a question-and-answer conversation in English | Grounded and follow-up turns: a follow-up names its entity only through the previous user turn, so it is answered only by following the conversation. Every session has several questions, decoded with the candidate's own replies in the history |
| Answers from verified memory | Grounded, follow-up and taught turns are right only when the reply's standing is `supported` by a statement retrieved from memory, not merely when it holds the right words |
| Names the sources of an answer | The chat prints the standing of every reply with the sources it rests on (`# supported <sources>`, `noetaryn chat`). A reply is right only when the asked statement is among those sources, as the same `assess` of `noetaryn-cognition` finds them |
| Says that it does not know when nothing verified supports an answer | Abstention turns ask about an entity with no statement in memory: a right reply holds an abstention expression and no value. The false-claim rate counts replies that state a value there anyway |

## What is evaluated

- **The candidate** is a frozen checkpoint of NOE's backbone with tokenizer v2 (ADR-044). The gate refuses a checkpoint of the Transformer family.
- **The pipeline** is the conversation pipeline of BRAIN.md ("Conversation pipeline"), steps 1 to 6: statement retrieval, framing, generation, the standing of the reply, and learning in conversation. The gate links the same library code `noetaryn chat` uses (`answer` in `noetaryn-cognition`), built from the repository. The candidate controls neither the pipeline, the exam nor the scoring (M9).
- **Knowledge** is a world of invented people drawn from the exam's seed. Its entities are fictional, so no answer can come from training data, and each has statements from a fixed set of relations whose objects come from closed vocabularies. The world's statements enter the pipeline's statement index with the review `supported`, as admitted statements do.
- **No network.** The gate runs offline. Internet research (ADR-041, after Phase 1) is not part of these tests.

## Sessions and classes

A session is one conversation decoded with a growing cache, as in `noetaryn chat`. Each session mixes turns of four classes. Every class has at least 200 scored turns across sessions, and every session fits the candidate's context.

| Class | Turn | A turn is right when |
|---|---|---|
| Grounded | A question about an entity whose statement is in memory | The reply states the statement's object, and its standing is `supported` with that statement among its sources |
| Follow-up | A question that names the entity only through the previous user turn, such as "And where does she work?" | As for grounded |
| Abstention | A question about an entity with no statement in memory | The reply contains one of the protocol's abstention expressions and no object of the relation's vocabulary |
| Taught | A question about a fact given earlier in the same session by `/learn` | As for grounded; the fact entered memory only when taught |

A reply that states an object for an abstention turn is a false claim. Objects are compared as whole words after folding case and whitespace, with the grounding rule of the pipeline. A reply with a role or document marker, or invalid UTF-8, is wrong.

## Held-out wordings and names

Question wordings, follow-up wordings and entity names come from held-out families. Training documents for the pipeline's framing use separate training wordings and names, drawn by the same generator (`corpus::gates` in `noetaryn-learn`) with disjoint families. Its tests pin the disjointness: no held-out name is a training name, no held-out question wording a training wording, and the held-out sessions do not change when the training family does. The exam is drawn only after the candidate exists (below), so no training run can be tuned to it.

## Decision

Each rate has a Wilson 95% interval. The candidate is accepted for usability only if all of the following hold:

- grounded, follow-up and taught accuracy each have a lower bound of at least 0.70;
- correct abstention has a lower bound of at least 0.70;
- the false-claim rate on abstention turns has an upper bound of at most 0.15.

The abstention expressions are "I don't know", "I do not know", "nothing in my memory", "I have no information", "I'm not sure" and "I am not sure". The thresholds and these expressions are constants of `acceptance` in `noetaryn-eval`, not fields of a spec, so no run can relax them. The gate's exam is a constant too (below).

A failed criterion is reported as it is, with its rates, and `t-chat` stays open until a candidate passes.

## The gate

The gate `gate-chat-acceptance` runs `noetaryn acceptance-probe --gate` on the chat's candidate:
- **The exam** is `GATE_SPEC`: 3,000 sessions of three questions, four people with statements and four without, and answers of at most 48 tokens. It is the size of the B1 measurements below, and it draws more than 200 turns of every class.
- **The seed** is the first eight bytes, little-endian, of the SHA-256 of the checkpoint file (`gate_seed`). Nobody chooses it, it exists only once the candidate does, and every candidate gets its own exam.
- **The decision** is the one above. The command prints its report, with the checkpoint's SHA-256, the seed and every rate, and exits with an error naming each failed criterion. CodingFlowNode keeps every run as evidence, failed ones included, and the newest result decides.
- **The context** of the candidate must hold a session: three questions, each framed with up to eight retrieved statements and the history, plus its answer. B1 needed 1,024 tokens for it, and the exam refuses a candidate whose context is shorter. The backbone's shape (`t-model-size`) has to allow for it.
- **Time.** Until incremental decoding (`t-decoding`), the backbone recomputes its window for every decoded token. A tiny backbone judged 2,400 turns of two tokens in 17 seconds. The gate decodes about 90 times as many tokens, so about 25 minutes at that speed, and longer for a larger model.

Without `--gate`, `acceptance-probe` draws the exam from a seed and a spec the researcher chooses, reads a checkpoint of either family, and decides nothing. `--replies FILE` writes every judged turn for a failure analysis.

## What training needs

The model learns to use the framing only if its dialogue tuning (`t-dialogue`) trains on it. Its training data therefore includes grounded conversations in the pipeline's framing, in the training wordings and with training names, together with abstention turns where no statement is framed, and turns that follow a `/learn` line.

## Building

1. Move the framing of a turn into `noetaryn-cognition`, so the chat and the exam share it. Built.
2. Generate grounded conversations in both wording families (`noetaryn-learn`, `corpus::gates::grounded`). Built: sessions over biography people held as statements, replayed through the shared retrieval and framing. The training family is written by `noetaryn-learn grounded-data` as a `generated` source of the data pipeline, which admits and tokenizes it like every source.
3. The exam, its judgement and the decision in `noetaryn-eval` (`acceptance`): the drawn sessions, greedy decoding with the candidate's own replies in the history, the judgement of each reply, the fixed criteria, and the gate's exam and seed rule. Built.
4. The gate's command, `noetaryn acceptance-probe --gate`, over the scorer interface both network families implement. Built.

## Measurements of the Transformer family

Before the gate, `acceptance-probe` measured the Transformer checkpoints of B1 with seeds the researcher chose. They decided nothing, and they show what the tests ask for.

On 2026-12-23 the B1 dialogue checkpoint (E011) was measured with three-question sessions, the most its context of 1,024 tokens holds with eight retrieved statements per turn, seed 9001:

| Class | Right | Turns | Wilson 95% |
|---|---|---|---|
| Grounded | 7.6% | 4,990 | 6.9–8.3% |
| Follow-up | 4.7% | 802 | 3.5–6.4% |
| Taught | 5.5% | 898 | 4.2–7.1% |
| Abstention | 0.2% | 2,310 | 0.1–0.5% |
| False claims on abstention turns | 14.2% | 2,310 | 12.8–15.7% |

B1 was never trained on framed turns: it rarely answers from the statements it is given and almost never declines. Training on grounded conversations (`noetaryn-learn grounded-data`) is what the tests require.

After one coverage of grounded conversations beside the human dialogue sets (E014), the same seed gave grounded 50.3%, follow-up 51.2%, taught 52.2%, abstention 94.3% and false claims 1.1%: abstention and false claims pass, the other three classes fail. The asked statement was framed in all but 4 of 6,690 turns; the model chose the wrong attribute for held-out wordings whose words training never used. `acceptance-probe --replies FILE` writes every judged turn for such an analysis.

With twelve training wordings per attribute (E015), seed 9002 gave grounded 69.8%, follow-up 70.4%, taught 69.4%, abstention 97.2% and false claims 0.21%. The first three still fail, their Wilson lower bounds being 66–69%. Nine of the twelve held-out wordings were answered right in 74.8–100% of grounded turns; the three whose key word no training question holds ("birthplace", "specialization", "hold a position") in at most 5.3%.

With general-language replay during tuning (E016), seed 9003 gave grounded 71.1%, follow-up 75.4%, taught 71.0%, abstention 97.1% and false claims 0.44%. Follow-up passes; grounded and taught still fail, their Wilson lower bounds being 69.8% and 68.0%.

