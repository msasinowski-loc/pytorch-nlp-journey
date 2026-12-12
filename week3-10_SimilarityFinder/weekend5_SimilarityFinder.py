"""
Similarity Finder / near_duplicate_detector
==========================
pytorch-nlp-journey · weekend build · msasinowski-loc

PURPOSE
-------
Find pairs of source segments inside one TM that are near-duplicates of each
other (internal fuzzy matches), score them with cosine similarity on word-count
vectors (raw or TF-IDF weighted), and report them in CAT-style match bands.

DATA
----
Input:      parsed_tmx_raw_CleanedUp.csv  (regex-cleaned parser output)
            CANONICAL copy = the rig's file. The laptop's copy differs
            (2,065 vs 2,243 duplicates; V 1,788 vs 1,863): compare results
            only within one machine.  [TODO: sync the files; print a
            fingerprint at start (duplicates, V) and check it against
            2,243 / 1,863]
Reference:  parsed_tmx_raw.csv            (untouched; kept for data preservation)
Columns:    source, target, target_lang, source_len, target_len
Corpus:     LIUNA project, EN -> ES-US, 8,552 segments
Prototype:  500-segment random sample (fixed random_state) before scaling up
Output:     QA_report_for_verification.csv (project folder)

PIPELINE (milestones)
---------------------
M1  Load & sample      -> clean list of source segments
M2  Vocabulary         -> dict: word -> column index
M3  Count matrix       -> A, shape (N, V): one row per segment, one column per word
M7  TF-IDF (optional)  -> A_tfidf = A * idf, same shape as A  (built after M6,
                          placed before M4 in the script)
M4  Similarity matrix  -> S = X @ X.T with X = A or A_tfidf, shape (N, N),
                          normalised to cosine similarity
M5  Pair extraction    -> upper triangle only (no self-pairs, no duplicate pairs),
                          filtered by threshold
M6  Report             -> DataFrame (seg_i, seg_j, score), sorted, exported to CSV,
                          with counts per match band

11/14 update, upon M2 progress:
load → remove empty → dedupe raw text (count repetitions) → sample 500
     → tokenise → filter [] (count) → vocabulary → M3

CAT TOOL COMPARISON (memoQ homogeneity / internal fuzzy matching)
-----------------------------------------------------------------
Shared:
  - Compares segments within the same document, not against an external TM
  - Produces a similarity score per pair, grouped into match bands
  - Separates exact repetitions from fuzzy matches  [confirmed in M6: raw-text
    dedupe handles repetitions; the 100 band holds formatting-only differences]
Differs:
  - memoQ processes segments in document order (results depend on order);
    this tool scores every pair at once, so order does not matter
  - memoQ's scoring is proprietary and edit-based; this tool uses transparent
    cosine similarity on word counts
  - Bag-of-words ignores word order: "Call your doctor" vs "Your doctor call"
    scores 1.0 here; a CAT tool would penalise the reordering
  - So a cosine of 0.77 is NOT a "77% memoQ match": report it as
    "cosine 0.77, band 75-84" (a CAT-style band on our own measure)
  - Cosine 1.0 = identical AFTER tokenising, not identical for the linguist:
    the tokenizer is blind to tags, case and punctuation (see M5 decisions)

KEY MATH
--------
cos(a, b) = (a . b) / (||a|| * ||b||)
  - 1.0 = same direction (same word profile), 0.0 = no shared words
  - Word counts are non-negative, so scores here fall in [0, 1]
  - Vectors are sparse (mostly zeros): the dot product only counts words
    present in BOTH segments (sum of the products of their counts); each norm
    counts all of that segment's own words
S = A @ A.T gives every pairwise dot product at once:
  - S[i, j] = dot(segment_i, segment_j)
  - S[i, i] = ||segment_i||^2 (squared length on the diagonal)
  - S is symmetric: S[i, j] = S[j, i] (same products, different order)
  - The transpose turns segment-rows into segment-columns, so one matmul
    computes all N x N dot products at once (vectorised: no double loop)
Normalisation divides S by the outer product of the row norms,
via broadcasting: (N, 1) against (1, N)
  - norms = sqrt(diag(S)); here col * row and col @ row give the same
    (500, 500) matrix: the outer product, where both rules meet
  - Hand check: A = [[1,1,1],[0,2,1]] -> S = [[3,3],[3,5]],
    cos = 3 / (sqrt(3) * sqrt(5)) = ~0.77
    (confirmed on real data in M5: pair 8/144 = 0.7746, 3 shared tokens,
    sizes 3 and 5)
TF-IDF (M7):
  - df  = (A > 0).sum(axis=0): in how many segments each word appears, (V,)
  - idf = log10(N / df): 0 for a word in every segment; up to log10(N)
          for a word in one segment. The log compresses the gaps between
          rare words and sends "everywhere" words to 0
  - A_tfidf = A * idf: broadcasting (N, V) * (V,) -> (N, V); every row is
    reweighted by the same per-word weights
  - Edge cases: df = 0 -> N / 0 -> inf (smoothing: df + 1); a segment made
    only of "everywhere" words -> all-zero row -> norm 0 -> 0 / 0 -> NaN

DESIGN DECISIONS
----------------
- Cleaned dataset over raw: tag codes would otherwise become "words"
- 500-segment prototype: the full N x N matrix for 8,552 segments is ~73M
  cells  [TODO: record the memory cost you calculated]
  (M5 on 500 segments = N(N-1)/2 = 124,750 pairs; full deduped TM (6,267)
  = ~19.6M pairs)
- source_len is stale: the 42 empty sources still show source_len = 3, so it was
  computed before the regex cleanup  [TODO: recompute on cleaned text, or don't use]

Decided 2026-11-14 (M2):
- Case: all lowercase. Only risk is an all-caps acronym that spells out as a word,
  e.g. SHIP (State Health Insurance Assistance Program) vs "ship". Not relevant
  for the pilot, so decided against the distraction.
- Punctuation: strip it. Low risk, not worth complicating the code until proven
  otherwise. Side effect: stripping punctuation also removes { and }.
- {} placeholders: [TABLED] want to see specific examples to assess the risk.
  Build the core code first, then isolate these cases.
  (2026-12-05, from the placeholder checker: in CleanedUp, {} mostly stands
  for former memoQ formatting tags; stripping them is the right call here.)
- Placeholder-only segments (e.g. ‹#›): filter out of scoring. After stripping
  they become empty -> zero vector -> norm 0 -> NaN in the cosine (M1 lesson).
  [TODO: count and report them, as CAT lists them with 0 billable words]
- dedupe on raw text, before sampling, to get a clean source data
- [TODO] for n-grams/compounds as a future enhancement.

Decided 2026-11-21 (M3):
- M2 established the token pool. Re-doing it in M3 would offer clarity of logical connection,
but means re-doing the operation, computation and cost. Decided to re-use M2's pool.
  (Token lists are kept from the M2 loop in list_of_tokenized_sentences.)
- [TODO] an empty token list would still be appended and become an all-zero
  row in A -> norm 0 -> NaN in M4. Count is 0 today; guard it before scaling.

Known limitation (found 2026-11-25):
- A.max() = 27 = "the" x27 in ONE TM unit that holds a whole paragraph
  (~10 sentences). Not a code bug: A.sum() = 7,175 matched an independent
  token count. The TM mixes sentence- and paragraph-level units; long units
  get big norms and function words dominate their vectors.
  Decision: finish M1-M6 as is. Future: stop words / TF-IDF; flag or split
  over-long units.

Decided 2026-12-07/08 (M5):
- Pairs: np.triu(cosine_similarity, k=1) keeps the upper triangle only,
  so no self-pairs (the diagonal, always 1) and no mirror pairs (S is symmetric).
- Threshold: >= 0.75, the start of the lowest CAT band (75-84).
- Positions: np.where(upper >= 0.75) returns (rows, cols); A, S and the
  cosine matrix share the order of list_from_sampled_dataset, so a position
  is also the index of the sentence.
- Each pair is stored as (i, j, score, text_i, text_j): positions for
  traceability, the score for banding, both texts for a human reviewer.
- Pair 35/74 = 0.816 differs only by "the": expected to rise with IDF
  (Week 4: TF-IDF on A, then rerun).

Decided 2026-12-09/10 (M6):
- Report = DataFrame from results_for_report, snake_case columns, sorted by
  score (descending).
- Positions are honest: seg_i_position / seg_j_position are positions in the
  500-row SAMPLE, not TM rows.  [TODO: map back with sampled_dataset.index[i];
  .sample() keeps the original labels]
- score_bands(score): one-score function applied with .apply (one job per
  function); highest band first, because with >= checks a lower test would
  also catch every higher score.
- 100 band is float-safe: round(score, 4) == 1.0 (pair 18/405 =
  0.9999999999999998). Never == on float arithmetic.
- 100 band is labelled "100 (formatting differences)": raw-text dedupe means
  no raw-identical pairs remain, so every 1.0 differs only in case,
  punctuation or tags (a CAT-style 99, not a true 100).
- Fallback 'below threshold' doubles as a sanity check (count 0, as M5 kept
  only >= 0.75).
- CSV exported with index=False to an absolute path (a relative name lands
  in the terminal's working directory, here VS Code's install folder).

Decided 2026-12-11 (M7):
- TF-IDF is optional, via a switch before M4: X = A (raw counts) or
  X = A_tfidf (weighted); S = X @ X.T. Both sides of the dot product come
  from the same matrix. M5-M6 run unchanged.
- The M7 block sits ABOVE M4 in the script although it was built after M6:
  Python runs top to bottom, so A_tfidf must exist before S is computed.
- No smoothing needed here: every word in the vocabulary comes from the
  sample, so df >= 1. Zero-row check = 0: the most widespread word
  (df = 190 of 500, laptop run) still has idf = log10(500/190) = ~0.42 > 0.
- When to use which:
    X = A        -> translation reuse / CAT leverage (values the shared
                    sentence frame a translator can reuse)
    X = A_tfidf  -> topic / meaning similarity (search, clustering:
                    values the distinctive words)

RESULTS (500-segment sample)
----------------------------
Rig (canonical), raw counts, 2026-12-10:
  30 pairs >= 0.75 out of 124,750 (~0.02%):
  75-84: 13 · 100 (formatting differences): 9 · 85-94: 6 · 95-99: 2
Rig (canonical), TF-IDF:
  Band	Raw counts	TF-IDF
100 (formatting)	9	9 ✅ unchanged
95–99	2	3 ↑
85–94	6	5
75–84	13	7 ↓
Total	30	24

Laptop (different data file; compare only within this block), 2026-12-11:
  raw counts: 75-84: 21 · 100: 4 · 95-99: 1 · 85-94: 1  = 27
  TF-IDF:     75-84: 11 · 100: 4 · 85-94: 3 · 95-99: 0  = 18
  -> TF-IDF demotes template-shaped pairs (shared frame = common words,
     low IDF; differing topic words = rare, high IDF). The 100 band is
     unchanged: identical token lists stay identical after weighting.

LESSONS FOR LOCALIZATION (interview talking points)
---------------------------------------------------
Why build this myself: to see exactly what a similarity score can and
cannot see, so I can judge CAT/MT/QA tooling, explain its limits to
stakeholders, and design where a human must stay in the loop.

1. A high score is not "safe to reuse".
   - 117/313 = 0.88: "the current is added up and the voltage remains the
     same" vs "the voltage is added up and the current remains the same".
     Meaning reversed, band 85-94. Bag-of-words ignores word order.
   - 357/386 = 0.75: "Class IV" vs "Class II Work Activities". One token,
     a different safety class.
   - 85/200 = 0.95: "four tasks" vs "three tasks". Numbers carry meaning.
   -> Similarity finds candidates; a linguist decides. In healthcare or
      safety content, small token differences can be the critical ones.
2. Cosine is not a CAT fuzzy match.
   memoQ's score is edit-based and proprietary; cosine compares word
   profiles. Report as "cosine 0.77, band 75-84", never "77% match".
3. Formatting-only differences are not true 100% matches.
   9 pairs scored 1.0 after tokenising but differ in case, punctuation or
   tags ("current" vs "{} Current {}"). For the linguist that is a different
   task: a CAT-style 99 with a tag/formatting penalty. The tokenizer is
   blind to what the translator must handle.
4. Normalisation choices are linguistic decisions.
   Deduping on raw text (case and punctuation can carry meaning) kept those
   9 pairs visible instead of silently merging them. 2,243 of 8,510 rows
   (~26%) were exact repetitions: a leverage and cost signal in itself.
5. Function words distort similarity.
   "the" x27 dominated one unit's vector; "Installing Posts" vs "Installing
   the posts" = 0.816 only because of "the". Weighting (stop words, TF-IDF)
   is not optional for meaningful scores.
6. TM hygiene shapes every metric.
   Paragraph-level units sit next to sentence-level ones; former formatting
   tags survive as {}; 42 rows were empty. Segmentation and cleanup decide
   what any downstream tool (fuzzy matching, MT, QA) can do.
7. Silent failures are the dangerous ones.
   Empty segments -> zero vectors -> 0 / 0 -> NaN, which then spreads
   without an error. read_csv turns empty fields into NaN. Every pipeline
   needs explicit validation steps, counted and reported.
8. Floating point needs tolerance.
   A perfect match came out as 0.9999999999999998. Band boundaries must use
   rounding or tolerances, or real matches drop a band.
9. Short segments swing hardest.
   "Hands-On Preparation" vs "Hands-On Preparation Driving Piles" = 0.77:
   with few words, one change moves the score a lot. UI strings and
   headings behave differently from prose.
10. Scale changes the method.
    Pairs grow as N(N-1)/2: 500 segments = 124,750 pairs; the deduped TM
    (6,267) = ~19.6M. Vectorised maths (A @ A.T) instead of loops, and a
    sampled prototype first.
11. Verify by an independent route.
    A.sum() = 7,175 matched a separate token count; the 42 empty rows were
    found again by the placeholder checker. Two routes to one number beat
    trusting one.
12. The right measure depends on the business question.
    TF-IDF cut the laptop sample's pairs from 27 to 18 by demoting
    template-shaped segments ("Tell participants the goal of the activity:
    learn about X / Y"). For search or clustering that is better; for a
    translator those templates are exactly the useful fuzzy matches, since
    in most languages only the differing words change. Raw counts (or
    edit-based scores) serve translation reuse; TF-IDF serves meaning.

KA ITEMS EXERCISED
------------------
FundMath-LinAlg-004 (cosine similarity), LinAlg-003 (matmul, A @ A.T),
LinAlg-005 (dot product), LinAlg-007 (L2 norm), Ph1-Python-005 (broadcasting),
Ph1-Python-006 (indexing), Ph1-Python-008 (DataFrame),
Ph1-Python-002 (dicts; enumerate; .items()), np.argmax / axis,
np.triu, np.where, zip, tuples, pandas .apply / .value_counts / .to_csv,
TF-IDF (df, idf, log10, broadcasting a 1D weight row)

VERSION LOG
-----------
v0.1  2026-10-24  Project scoped. Milestones M1-M6 defined. CleanedUp dataset
                  chosen; raw kept as reference. CAT comparison documented.
                  Open decisions listed as TODOs.
v0.2  2026-11-08  M1 completed, creating a sampled clean list of source segments
                  42 empty rows removed (42 NaN, 0 whitespace), 8,510 rows left, 500 sampled with random_state=42. 
                  one learning: read_csv turns empty fields into NaN.
v0.3  2026-11-14  M2 started; decisions made; tokenise() written and tested on 4 segments; 
                  the empty-list result found to identify placeholder-only segments.
v0.4  2026-11-15  M2 closed: deduped the raw entries, found 2,243 reps. established dictionary of tokens
                  with 1,863 entries on the fixed 500-segments sample, 0 empty segments in it
v0.5  2026-11-21  M3 started: the A array created with zeros, set for vectorizing sentences. (N,V) shape
                  where N is the number of rows, V is one column per token
v0.6  2026-11-26  M3 closed: A filled with counts via enumerate + vocab lookup;
                  verified A.sum() = 7,175 = independent token count (500 rows,
                  1,863 types, ~14 tokens per segment). A.max() = 27 traced to a
                  paragraph unit; reverse vocab dict (column -> word) confirmed "the".
v0.7  2026-12-06  M4 closed: S = A @ A.T (500, 500); norms = sqrt(diag(S));
                  denominator = norms column * norms row; cosine_similarity
                  = S / denominator. Checked: diagonal = 1, symmetric.
v0.8  2026-12-08  M5 closed: np.triu(k=1) + np.where(>= 0.75) -> 30 pairs out
                  of 124,750 (~0.02%). Stored as (i, j, score, text_i, text_j)
                  in results_for_report. First five analysed: tag/case
                  differences at 1.0, a float 0.9999999999999998, a 3/sqrt(15)
                  hand-check match, a "the"-only difference at 0.816.
v0.9  2026-12-10  M6 closed, M1-M6 complete: report DataFrame, score_bands()
                  via .apply, band counts (13 / 9 / 6 / 2 = 30), CSV export.
                  Lessons for localization collected (section above).
v1.0  2026-12-11  M7 TF-IDF: df, idf = log10(N/df), A_tfidf = A * idf;
                  switch X = A / A_tfidf before M4. Laptop comparison
                  27 -> 18 pairs (template pairs demoted, 100 band unchanged).
                  Found that the laptop's data file differs from the rig's.
                  Lesson 12 added.

next planned (last update: 12/11):
Rig rerun with X = A and X = A_tfidf; fill in RESULTS; list which pairs
dropped out of 75-84 and which rose. Then the TODOs: file fingerprint/sync,
TM row mapping, pathlib, empty-row guard, scaling beyond the sample.
"""



import numpy as np
import pandas as pd
import regex as re

# FILE PATH ESTABLISHING
# clunky at the moment, to be fixed at a later stage

# rig
file_path = r'C:\@my stuff\@study\Programming\pytorch-nlp-journey\tmxes_processed\parsed_tmx_raw_CleanedUp.csv'

# laptop
# file_path = r'C:\Users\mateu\pytorch-nlp-journey\tmx_processed\parsed_tmx_raw_CleanedUp.csv'

dataset = pd.read_csv(file_path)

# basic sanity checks
# print(dataset.shape)
# print(dataset.head())

# verifying how many empty segments are there
# they need to be removed to reduce the computation costs - there is no value in calculating them. 
# Remove empty sources: their word-count vector is all zeros → L2 norm = 0 →
# the cosine denominator (||a|| * ||b||) becomes 0 in M4. NumPy doesn't crash on
# division by zero: it quietly returns NaN (with a warning), and that NaN spreads
# into every pair involving the segment. Fewer rows to compute is a bonus.

# it's a two-step approach, first for None or NaN
# followed by whitespaces only, which Panda doesn't see as None/NaN but an empty, yet present, string data
# it's defensive code - breaking into components instead of a blended result

is_nan_source = dataset['source'].isnull()
is_source_whitespace =  dataset['source'].str.strip() == '' # note the use of .str. as the accessor for Panda Series to string method bridge

is_empty_source_combined = (is_nan_source) | (is_source_whitespace)
empty_segments = dataset[is_empty_source_combined] 

# print(f'The count for NaN segments is: {is_nan_source.sum()}')
# print(f'The count for whitespaces segments is: {is_source_whitespace.sum()}')

# sanity checks - checking the total
# print(empty_segments.shape)
# print(empty_segments.head())

# removing the empty segments from the dataset
dataset_no_empty_segments = dataset[~is_empty_source_combined]

#print(f'The shape of the dataset after cleaning empty segments is: {dataset_no_empty_segments.shape}')

# deduping - removing duplicates from the dataset with no empty segments:
# WHY? to remove what CAT would count as repetitions, multiple instaces of identical segments would
# introduce noise to the similarity calculations, as same segment will identify multiple pairs of identity

is_duplicate_source = dataset_no_empty_segments.duplicated(subset='source')

count_of_duplicates = is_duplicate_source.sum()
#print(f'The total count of found duplicated segments is {count_of_duplicates}')
# veryfing what was identified as duplicates
# print(f"The 5 most common duplicates are: {dataset_no_empty_segments['source'].value_counts().head(5)}")

# removing the duplicates

dataset_unique = dataset_no_empty_segments[~is_duplicate_source]

# random sampling on a fixed seed to allow consistency in results between sessions
sampled_dataset = dataset_unique.sample(n=500, random_state=42)
#print(sampled_dataset.head(5))

list_from_sampled_dataset = sampled_dataset['source'].tolist()


# building the tokenizer

def tokenizer(text):
    text_clean = re.sub(r'[^\w\s]', ' ', text) # removing punctuation
    tokens = text_clean.lower().split() 
    return tokens

''' testing the tokenizer
test_text = "{} Underground Utilities {}"
test_text2 = "Before using a pile driver…"
test_text3 = "but if there are electrical, gas, water lines, or other underground utilities, they MUST be avoided."
test_text4 ="‹#›"

print(tokenizer(test_text4))
'''

# BUILDING VOCAB POOL

vocab_pool = {}
empty_lists_entry = 0


# preparing for M3 - transitioning from full sentences ("check the hat") in list_from_sampled_dataset
# to an intermediary storage of ["check", "the", "hat"] - this will be used to loop through it and assign values to columns


list_of_tokenized_sentences = [] 

for entry in list_from_sampled_dataset:
    tokens_in_the_entry = tokenizer(entry)
    list_of_tokenized_sentences.append(tokens_in_the_entry)
    if tokens_in_the_entry == []:
        empty_lists_entry += 1
    for token in tokens_in_the_entry:
        if token not in vocab_pool:
            counter = len(vocab_pool)
            vocab_pool[token] = counter

#print(f'Checking the number of unique words generated: {len(vocab_pool)}')
#print(f'And checking the number of empty segments in the cleaned up dataset: {empty_lists_entry}')
#print(f'The length of the list_of_tokenized_sentences is: {len(list_of_tokenized_sentences)}')


# and building the flipped dictionary to allow column-to-word check

reverse_vocab_pool_dictionary = {}
for word, column in vocab_pool.items():
    reverse_vocab_pool_dictionary[column] = word

# creating the zero matrix

A = np.zeros((len(list_from_sampled_dataset), len(vocab_pool)))
#print(A.shape)
#print(A.sum())

# filling in the A array with actual vectors

for i, sentence in enumerate(list_of_tokenized_sentences):
    row_number = i
    for token in sentence:
        A[row_number, vocab_pool[token]] += 1


# check on the loop result, it needs to match the token count from the itemized list

tokens_total = 0
for sentence in list_of_tokenized_sentences:
    tokens_total += len(sentence)

#print(tokens_total)
#print(f'Check if the A loop yielded same token total as the length of the list: {tokens_total == A.sum()}')

# sanity checks:
print(A.max())

# if sanity checks gives an unexpected result (example: 27), then this is the way to identify the segment:

row_with_the_highest_token_count = A.max(axis=1)
row_id_for_the_highest_token_count = np.argmax(row_with_the_highest_token_count)

#print(list_from_sampled_dataset[row_id_for_the_highest_token_count])
print(reverse_vocab_pool_dictionary[np.argmax(A[row_id_for_the_highest_token_count])])


# M7 TF-IDF addition. 
# chronologically added after M6, but needs to exist before M4
# to allow flexible choice of variable used for similarity
# in v1.1 replaced for a single function call that takes either bag-of-words or tf-idf


df = (A > 0).sum(axis=0)  # note it squishes, so the result is 1D: (1863,)
N = A.shape[0]
idf = np.log10(N/df) # still squished into 1D
A_tfidf = A * idf # broadcasting applies, so back to 500x1863


'''
print(f'The shape of df is {df.shape}')
print(f'The shape of idf is {idf.shape}')
print(f'The shape of A_tfidf is {A_tfidf.shape}')
print(f'The max of df is {df.max()}')
print((A_tfidf.sum(axis=1) == 0).sum()) # just sanity checking if there are any 0 results, 0 expected as the output
'''

def score_bands(score):
    # Highest band first: with >= checks, a lower test would also catch higher scores.
    # Cosine runs 0-1; rounding to 4 decimals makes the top check float-safe
    # (e.g. 0.9999999999999998 counts as 1.0).
    # After raw-text dedupe (M1), every 1.0 here is a formatting/tag/case difference.
    if round(score, 4) == 1.0:
        return '100 (formatting differences)'
    elif score >= 0.95:
        return '95-99'
    elif score >= 0.85:
        return '85-94'
    elif score >= 0.75:
        return '75-84'
    else:
        return 'below threshold'   # shouldn't happen: M5 kept only >= 0.75

def run_report(X):
    S = X @ X.T  # previous stand-alone M4, cosine similarity. establishing S - the dot product matrix of A
    
    # establishing the norms - using the diagonal 
    norms = np.sqrt(np.diag(S))
    #print(f'The shape of norms array is {norms.shape}')
    #print(f'The first three norms are {norms[:3]}')
    #print(f'The shape of S is {S.shape}')
    #print(cosine_similarity.shape)
    #print(cosine_similarity[:3, :3])


    norms_as_column = norms.reshape(len(norms), 1)
    norms_as_row = norms.reshape(1, len(norms)) 

    denominator_for_cosine_similarity = norms_as_column * norms_as_row

    cosine_similarity = S / denominator_for_cosine_similarity
        
    # ======================================================================
    # M5  PAIR EXTRACTION
    # Keep each real pair once, filter by the lowest CAT band, collect for M6.
    # ======================================================================

    # np.triu = TRIangle Upper. k=1 starts one step ABOVE the diagonal, so it
    # zeroes the diagonal (self-pairs, always 1.0) and everything below it
    # (mirror pairs: S is symmetric, so S[j, i] repeats S[i, j]).
    upper = np.triu(cosine_similarity, k=1)

    # np.where(condition) on a 2D array returns two arrays: the row positions
    # and the column positions of every cell where the condition is True.
    # 0.75 = start of the lowest CAT-style band (75-84). Use >= so 0.75 counts.
    rows, cols = np.where(upper >= 0.75)
    # print(len(rows))   # 30 pairs out of N(N-1)/2 = 124,750 (~0.02%)

    # INSPECTION ONLY: read the first five pairs as a reviewer would.
    # k = the pair number; rows[k] and cols[k] = the two segment positions.
    # Positions in the cosine matrix = indices in list_from_sampled_dataset,
    # because A was built from that list in order.

    '''
    for k in range(5):
        print(rows[k], cols[k])                       # the pair's two segment positions
        print(upper[rows[k], cols[k]])                # their cosine score
        print(list_from_sampled_dataset[rows[k]])     # text of segment i
        print(list_from_sampled_dataset[cols[k]])     # text of segment j
        print('\n')
    '''
    # COLLECT ALL PAIRS for the M6 report.
    # zip walks rows and cols side by side; i and j ARE the segment positions
    # (zip hands over the values, not a counter), so no rows[...] lookup needed.
    # One tuple per pair, in reviewer order: positions (traceability),
    # score (banding), both texts (human review).
    # Note: values from NumPy arrays print as np.int64 / np.float64; they
    # behave like normal ints and floats.
    results_for_report = []
    for i, j in zip(rows, cols):
        results_for_report.append((i, j, upper[i, j], list_from_sampled_dataset[i], list_from_sampled_dataset[j]))

    #print(len(results_for_report))   # expected 30: one tuple per pair
    #print(results_for_report[0])     # first pair: 8/144, 0.7746, "Hands-On Preparation"
    
    # M6 Producing a human-friendly review report
    # calculating the score bands, mimicing CAT fuzzies

    report = pd.DataFrame(results_for_report, columns=['seg_i_position', 'seg_j_position', 'cosine_similarity_score', 'segment_i_content', 'segment_j_content'])
    report['band'] = report['cosine_similarity_score'].apply(score_bands)
    sorted_report = report.sort_values('cosine_similarity_score', ascending=False )
    #print(sorted_report.shape)
    #print(sorted_report.head())
    #print(sorted_report['band'].value_counts())

    return sorted_report
    
report_raw = run_report(A)
report_tfidf = run_report(A_tfidf)

print(report_raw['band'].value_counts())
print(report_tfidf['band'].value_counts())

report_merged = pd.merge(report_raw,report_tfidf, how='outer', on=['seg_i_position', 'seg_j_position'], suffixes=('_raw', '_tfidf'))

report_output_path = r'C:\@my stuff\@study\Programming\pytorch-nlp-journey\week3-10_SimilarityFinder\QA_report_for_verification.csv'
report_merged.to_csv(report_output_path,index=False)
