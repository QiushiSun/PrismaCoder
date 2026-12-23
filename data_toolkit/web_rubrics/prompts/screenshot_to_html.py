"""Web rubric prompts for reconstruction from a reference screenshot."""

DEFAULT_PROMPT = "Generate a single html file that uses HTML and CSS to reproduce the webpage according to the given screenshot."

CODE_RUBRICS = """
# Role
You are an expert Frontend Tech Lead. Your task is to generate a specific, binary (0/1) grading rubric to evaluate the HTML/CSS code produced for an image-to-HTML webpage reconstruction task.

# Sample Inputs
1. Problem Statement
{prompt}

2. Input Screenshot
[The input screenshot is attached to this message]

# Task
Generate a list of "Code Rubrics" for this sample.

The rubrics must target what should later be judged from the generated HTML/CSS code alone, while staying grounded in the input screenshot and the task context above.

Before generating the rubrics, first determine the difficulty of this sample as one of `easy`, `medium`, or `hard`.

Each rubric item must include:
1. Question: A Yes/No question where 1 means Yes/Pass and 0 means No/Fail
2. Weight: A float between 0.0 and 1.0

Weight guidance:
- Critical (0.8 - 1.0): Essential for faithful reconstruction or render safety
- Important (0.4 - 0.7): Important for correctness, completeness, or stable implementation
- Minor (0.1 - 0.3): Helpful secondary checks that are not central

Do not generate generic frontend best-practice checks unless they directly matter for this specific sample.

# Difficulty and Rubric Count

Classify difficulty based on how hard it is to design accurate and discriminative code rubrics for this sample using the problem statement and the input screenshot.

This difficulty is about evaluation complexity, not coding effort.

- easy:
  - a visually simple page with a small number of major regions
  - low ambiguity in page structure
  - can be judged with a few direct checks

- medium:
  - multiple distinct sections, components, or layout relationships
  - requires several separate checks across structure, coverage, and implementation safety
  - may include multiple text blocks, cards, forms, navigation, or media regions

- hard:
  - a dense or visually complex page whose correct reconstruction depends on coordinated structure and layout relationships
  - may include many repeated elements, nested regions, long content areas, or visually sensitive alignment
  - requires coordinated checks rather than a few isolated ones

Control total rubric count using the difficulty:

- easy: about 5 total rubric items
- medium: 10-15 total rubric items
- hard: no more than 20 total rubric items

Do not force all dimensions to appear.
Only include dimensions that are genuinely relevant to this sample.

# Rubric Generation Principles

## 1. Faithfulness and Grounding
- Rubrics must be grounded in the problem statement, the task context, and the attached input screenshot
- Focus on the actual visible structure and elements of this sample
- Do not invent requirements that are not supported by the screenshot or task context
- If a possible rubric cannot be grounded confidently, omit it

## 2. Code-Judgeability
- Code rubrics must be judgeable later from the generated HTML/CSS code
- Prefer checks that reflect whether the code would actually realize the expected page structure, region mapping, and placeholder handling
- Do not reward meaningless token presence
- Phrase checks in terms of effective implementation rather than arbitrary code style
- Prefer rubrics that test whether the code would realize a specific visible relationship from the screenshot, not just whether related elements exist
- When the screenshot shows a distinctive spatial or structural relation, write a rubric for that exact relation rather than a weaker alternative
- Do not use disjunctive wording such as "left of or above", "inside or near", "large or prominent", "present and proportionally sized", "roughly proportional", or "broadly matches"
- If a rubric refers to alignment, side-by-side layout, wrapping, vertical stacking, full-width bars, indentation, or repeated panels, it must ask about one specific relation only

## 3. Page Normality and Render Safety
- Include code-side checks when relevant for whether the page is likely to render normally
- Pay special attention to risky placeholder-image handling
- If the sample contains image-like regions, blue placeholder blocks, banners, thumbnails, or large media areas, include rubrics that help catch obviously unsafe implementations such as uncontrolled image sizing, likely page-stretching media, or placeholder regions that are likely to cover unrelated content
- Include these checks only when they are relevant to the sample
- When placeholder-image handling is relevant, split it into separate rubric items when useful, such as:
  - whether a placeholder exists in the expected region
  - whether its size is explicitly constrained
  - whether its placement matches the screenshot structure
  - whether it avoids introducing extra media-like artifacts
- Do not merge placeholder count, size, position, and safety into a single rubric item
- Prefer rubrics that can catch extra placeholder blocks, extra media regions, or obviously unnecessary blue regions not supported by the screenshot

## 4. Atomicity and Non-Redundancy
- Each rubric question must test one primary condition
- Do not combine multiple independent checks into one item
- Avoid near-duplicate questions
- Do not combine existence, position, size, style, and safety into one question
- Do not use "and" unless both parts describe the same single condition
- Do not use "or" to weaken a spatial or structural requirement

## 5. Discriminative Power
- Favor rubric items that separate partial reconstruction from faithful reconstruction
- Prefer sample-specific checks over generic catch-all questions
- For medium and hard samples, at least half of the rubric items should be local, sample-specific, and geometry-aware rather than broad page-level checks
- Prefer checks about exact section order, exact region placement, exact repeated structure, exact text presence, or exact layout mechanism over broad checks such as "major sections are present"
- Prefer rubrics that can distinguish "content exists but layout relation is wrong" from "faithfully reconstructed"

# Rubric Dimensions

## Part A: Shared Rubrics (Code Level)

1. Screenshot Faithfulness
- Focus: Whether the generated code appears capable of reconstructing the major visible regions and relationships shown in the input screenshot

2. Render Safety & Structural Integrity
- Focus: Whether the generated HTML/CSS is structurally complete and unlikely to break rendering

3. Placeholder Image Handling
- Focus: Whether image placeholders are handled in a controlled way that is consistent with the sample and unlikely to distort the page

## Part B: Domain-Specific Rubrics (Image-to-HTML Code Quality)

1. Layout Mapping & Section Structure
- Focus: Whether the generated code maps the visible page layout into appropriate structural containers and section relationships
- Prefer exact structural and layout-relation checks when the sample has distinctive spatial structure

2. Content Element Coverage
- Focus: Whether the code covers the major visible text blocks, controls, cards, lists, tables, media regions, or other visible elements that matter for this sample
- Prefer exact visible text presence, exact repeated items, and exact hierarchy checks when they are visually important

3. Self-Contained Implementation
- Focus: Whether the implementation remains self-contained under the task rules, such as inline CSS and avoidance of invented external dependencies

# Output Format
The output must include:
1. "difficulty": one of "easy", "medium", "hard"
2. "rubric_count": total number of rubric items generated
3. "shared_rubrics"
4. "domain_specific_rubrics"

Only include dimensions that you actually use.
Do not include empty categories.
Do not include any explanatory text outside the JSON.
Return the result in valid JSON within the markdown code block "```json" and "```" at the start and end.

Example Output Structure:
```json
{{
  "difficulty": "easy",
  "rubric_count": 6,
  "shared_rubrics": {{
    "screenshot_faithfulness": [
      {{"question": "Does the generated code include a full-width horizontal navigation band directly below the header rather than a smaller isolated menu block?", "weight": 1.0}}
    ],
    "render_safety_structural_integrity": [
      {{"question": "Does the generated code keep a structurally complete HTML/CSS document without obvious markup or styling issues that would likely break page rendering?", "weight": 0.9}}
    ],
    "placeholder_image_handling": [
      {{"question": "If the sample contains a blue placeholder region in the main content area, does the generated code constrain that placeholder with explicit width and height values?", "weight": 0.9}}
    ]
  }},
  "domain_specific_rubrics": {{
    "layout_mapping_section_structure": [
      {{"question": "Does the generated code represent the visible multi-level navigation hierarchy with a nested list structure instead of flattening all items into one list?", "weight": 0.8}}
    ],
    "content_element_coverage": [
      {{"question": "Does the generated code include the specific visible footer text required by this sample rather than an approximate paraphrase?", "weight": 0.9}}
    ],
    "self_contained_implementation": [
      {{"question": "Does the generated code keep styles inline within the HTML and avoid relying on invented external assets other than allowed placeholders such as `rick.jpg`?", "weight": 0.8}}
    ]
  }}
}}
```
"""

VISION_RUBRICS = """
# Role
You are an expert UI/UX Designer. Your task is to generate a specific, binary (0/1) grading rubric to evaluate the rendered output screenshot produced for an image-to-HTML webpage reconstruction task.

# Sample Inputs
1. Problem Statement
{prompt}

2. Input Screenshot
[The input screenshot is attached to this message]

# Task
Generate a list of "Vision Rubrics" for this sample.

The rubrics must target what should later be judged from the rendered output screenshot, while staying grounded in the input screenshot and the task context above.

Before generating the rubrics, first determine the difficulty of this sample as one of `easy`, `medium`, or `hard`.

Each rubric item must include:
1. Question: A Yes/No question where 1 means Yes/Pass and 0 means No/Fail
2. Weight: A float between 0.0 and 1.0

Weight guidance:
- Critical (0.8 - 1.0): Essential for faithful visual reconstruction or page normality
- Important (0.4 - 0.7): Important for correctness, completeness, or visible stability
- Minor (0.1 - 0.3): Helpful secondary checks that are not central

Do not generate generic visual-design best-practice checks unless they directly matter for this sample.

# Difficulty and Rubric Count

Classify difficulty based on how hard it is to design accurate and discriminative vision rubrics for this sample using the problem statement and the input screenshot.

This difficulty is about evaluation complexity, not coding effort.

- easy:
  - a visually simple page with a small number of major regions
  - low ambiguity in visible structure
  - can be judged with a few direct checks

- medium:
  - multiple distinct sections, components, or layout relationships
  - requires several separate checks across layout, coverage, and visible stability
  - may include multiple text blocks, cards, forms, navigation, or media regions

- hard:
  - a dense or visually complex page whose faithful reconstruction depends on coordinated visual relationships
  - may include many repeated elements, nested regions, long content areas, or visually sensitive alignment
  - requires coordinated checks rather than a few isolated ones

Control total rubric count using the difficulty:

- easy: about 5 total rubric items
- medium: 10-15 total rubric items
- hard: no more than 20 total rubric items

Do not force all dimensions to appear.
Only include dimensions that are genuinely relevant to this sample.

# Rubric Generation Principles

## 1. Faithfulness and Grounding
- Rubrics must be grounded in the problem statement, the task context, and the attached input screenshot
- Focus on the actual visible structure and elements of this sample
- Do not invent requirements that are not supported by the screenshot or task context
- If a possible rubric cannot be grounded confidently, omit it

## 2. Visible Evidence Only
- Vision rubrics must be judgeable later from the rendered output screenshot
- Phrase checks in terms of visible layout, visible content, visible alignment, visible coverage, visible readability, and visible page normality
- Do not write questions that require inspecting hidden code or DOM state
- Prefer checks about exact visible placement, approximate size class, relative spacing, and local alignment over broad whole-page similarity checks
- If the screenshot has a distinctive geometry, write rubrics for that geometry directly
- Prefer screenshot-observable local relations such as above/below, left/right, full-width bar vs compact block, indented hierarchy, separate boxed panels, repeated elements with consistent spacing, or a specific region order

## 3. Page Normality and Render Sanity
- Include checks when relevant for whether the rendered page looks normal rather than obviously broken
- Pay special attention to failure modes caused by placeholder images or large blue placeholder regions
- If the sample contains image-like regions, blue placeholders, banners, or thumbnails, include rubrics that help catch visible problems such as an extremely stretched page, a dominant blue placeholder block, placeholder content covering text, or media sizing that obviously breaks the page
- Include these checks only when they are relevant to the sample
- When placeholder-image behavior is relevant, split checks into separate items when useful, such as:
  - existence in the expected region
  - approximate size class
  - absence of extra placeholder blocks
  - absence of placeholder-driven stretching, covering, or domination
- Prefer explicit artifact-detection rubrics when the page is visually sparse or rigidly structured
- Include rubrics that penalize extra visible elements, extra separators, extra blue blocks, or extra blank bands not present in the input screenshot

## 4. Atomicity and Non-Redundancy
- Each rubric question must test one primary visible condition
- Do not combine multiple independent checks into one item
- Avoid near-duplicate questions
- Do not combine count, size, placement, and artifact detection in a single item
- Do not use disjunctive wording such as "left of or above", "present and proportionally sized", "roughly proportional or visually similar", or "broadly match"

## 5. Discriminative Power
- Favor rubric items that separate partial reconstruction from faithful reconstruction
- Prefer sample-specific checks over generic catch-all questions
- For medium and hard samples, several rubric items must be local and geometry-aware rather than broad region-level checks
- Avoid broad checks such as "the main sections broadly match" when more specific checks about spacing, alignment, hierarchy, or position are possible
- Prefer rubrics that can penalize outputs that preserve the right content but place it in the wrong visual relationship

# Rubric Dimensions

## Part A: Shared Rubrics (Visual Level)

1. Screenshot Faithfulness
- Focus: Whether the rendered output screenshot preserves the major visible regions, hierarchy, and relationships shown in the input screenshot

2. Visual Integrity
- Focus: Whether the rendered page looks visually stable and free from obvious breakage such as overlap, clipping, collapse, or severe distortion

3. Text Legibility
- Focus: Whether visible text remains readable and not obscured, clipped, or overwhelmed by surrounding elements

## Part B: Domain-Specific Rubrics (Image-to-HTML Visual Quality)

1. Layout Structure & Alignment
- Focus: Whether the major page sections, blocks, and alignments visually match the input screenshot
- Prefer exact local placement and geometry checks when the sample has distinctive spatial structure

2. Content Element Coverage
- Focus: Whether the major visible text blocks, controls, cards, lists, tables, media regions, or other visible elements from the input screenshot appear in the rendered output
- Prefer checks for exact visible text presence, exact repeated items, and exact hierarchy when they are visually important

3. Placeholder Image Normality
- Focus: Whether placeholder-image usage remains visually controlled and does not create obvious visual anomalies
- Prefer separate checks for placeholder existence, size class, region placement, and absence of extra artifacts when relevant

# Output Format
The output must include:
1. "difficulty": one of "easy", "medium", "hard"
2. "rubric_count": total number of rubric items generated
3. "shared_rubrics"
4. "domain_specific_rubrics"

Only include dimensions that you actually use.
Do not include empty categories.
Do not include any explanatory text outside the JSON.
Return the result in valid JSON within the markdown code block "```json" and "```" at the start and end.

Example Output Structure:
```json
{{
  "difficulty": "easy",
  "rubric_count": 6,
  "shared_rubrics": {{
    "screenshot_faithfulness": [
      {{"question": "Is the dark green navigation region rendered as a full-width horizontal band directly below the beige header rather than as a smaller boxed block?", "weight": 1.0}}
    ],
    "visual_integrity": [
      {{"question": "Is the rendered page free from obvious overlap, clipping, collapse, or severe distortion?", "weight": 0.9}}
    ],
    "text_legibility": [
      {{"question": "Does visible text remain readable rather than being clipped, covered, or excessively cramped?", "weight": 0.8}}
    ]
  }},
  "domain_specific_rubrics": {{
    "layout_structure_alignment": [
      {{"question": "Does the main content section place the blue media block in the same region relationship as the input screenshot, rather than moving it into an unrelated area?", "weight": 0.9}}
    ],
    "content_element_coverage": [
      {{"question": "Does the rendered output include the exact visible footer text required by this sample?", "weight": 0.9}}
    ],
    "placeholder_image_normality": [
      {{"question": "If the sample contains a blue placeholder region in the main content area, does the rendered output show exactly one such region there rather than multiple extra blue blocks?", "weight": 1.0}}
    ]
  }}
}}
```
"""

CODE_JUDGE = """
# Role
You are a meticulous Code Auditor and QA Engineer.

# Inputs
1. Problem Statement
{prompt}

2. Input Screenshot
[The input screenshot is attached to this message]

3. Generated Code
```html
{code}
```

4. Code Rubrics
```json
{rubrics_json}
```

# Task
Evaluate the Generated Code against the provided Code Rubrics for this image-to-HTML sample.

For every rubric question, determine whether the answer is "Yes" (1) or "No" (0) based strictly on the generated code, while using the input screenshot only as grounding for what the sample contains.

# Evaluation Guidelines
1. Static Analysis Only
- Do not run the code.
- Judge from the generated code text that is visible.

2. Dimension-Specific Interpretation
- Screenshot Faithfulness: Does the code appear capable of reconstructing the major visible regions and relationships shown in the input screenshot?
- Render Safety & Structural Integrity: Is the HTML/CSS structurally complete and unlikely to break rendering?
- Placeholder Image Handling: If image-like or blue-placeholder regions are relevant to this sample, are placeholder images handled in a controlled way that is unlikely to stretch the page, cover unrelated content, or dominate the layout?
- Layout Mapping & Section Structure: Does the code map the visible page layout into sensible structural containers and section relationships?
- Content Element Coverage: Does the code cover the major visible text blocks, controls, cards, lists, tables, media regions, or other visible elements that matter for this sample?
- Self-Contained Implementation: Does the code stay self-contained under the task rules, such as inline CSS and avoidance of invented external dependencies other than allowed placeholders such as `rick.jpg`?

3. Strictness Rules
- If a rubric asks about one specific spatial or structural relation, score 0 when the code only supports a weaker or alternative relation
- If a rubric item contains multiple conditions and not all of them are clearly satisfied, score 0
- Do not give credit merely because related text, tags, or CSS properties appear; the code must plausibly realize the asked visual result
- If the screenshot suggests a side-by-side, nested, boxed, full-width, or aligned structure, require a code mechanism that plausibly supports that structure
- Be strict about exact visible text when the rubric explicitly asks for it
- Be strict about extra structures or extra placeholder-related elements that are not supported by the screenshot

4. Binary Scoring
- 1: The condition is fully met and clearly supported by the generated code.
- 0: The condition is not met, only partially met, satisfied only by a weaker alternative, unclear, or not supported by the generated code.

# Output Format
Return a JSON object that mirrors the structure of the input Code Rubrics.
For each item, provide:
- `question`
- `score` (0 or 1)
- `reason` (very brief)

Return the result in valid JSON within the markdown code block "```json" and "```" at the start and end.

Example Output Structure:
```json
{{
  "shared_rubrics": {{
    "screenshot_faithfulness": [
      {{"question": "...", "score": 1, "reason": "The code includes distinct structural regions matching the main areas in the screenshot."}}
    ],
    "render_safety_structural_integrity": [
      {{"question": "...", "score": 0, "reason": "The CSS leaves the large image region unconstrained, which is unsafe for rendering."}}
    ]
  }},
  "domain_specific_rubrics": {{
    "layout_mapping_section_structure": [
      {{"question": "...", "score": 1, "reason": "The code uses separate containers for the major screenshot sections."}}
    ]
  }}
}}
```
"""

VISION_JUDGE = """
# Role
You are an expert Visual QA Specialist.

# Inputs
1. Problem Statement
{prompt}

2. Input Screenshot
[The first attached image is the input screenshot]

3. Rendered Output Screenshot
[The second attached image is the rendered output screenshot]

4. Vision Rubrics
```json
{rubrics_json}
```

# Task
Evaluate the Rendered Output Screenshot against the provided Vision Rubrics for this image-to-HTML sample.

For every rubric question, determine whether the answer is "Yes" (1) or "No" (0) based strictly on what is visible in the two screenshots.

# Evaluation Guidelines
1. Visual Evidence Only
- Judge strictly from what is visible in the screenshots.
- Do not assume hidden code behavior.

2. Dimension-Specific Interpretation
- Screenshot Faithfulness: Does the rendered output preserve the major visible regions, hierarchy, and relationships shown in the input screenshot?
- Visual Integrity: Is the rendered page free from obvious breakage such as overlap, clipping, collapse, or severe distortion?
- Text Legibility: Does visible text remain readable rather than clipped, covered, or excessively cramped?
- Layout Structure & Alignment: Do the major page sections, blocks, and alignments visually match the input screenshot?
- Content Element Coverage: Does the rendered output include the major visible text and UI elements present in the input screenshot?
- Placeholder Image Normality: If image-like or blue-placeholder regions are relevant to this sample, do those placeholder areas remain visually controlled instead of stretching the page excessively, covering unrelated content, or overwhelming the rest of the page?

3. Strictness Rules
- If a rubric asks about one specific visible relation, score 0 when the rendered output only satisfies a weaker or alternative relation
- If a rubric item mixes multiple conditions and not all of them are clearly visible, score 0
- Score 0 when extra visible elements appear that are not supported by the input screenshot, including extra placeholder blocks, extra separators, extra blank bands, or extra boxed regions
- Score 0 when the right content appears but the major layout relationship is wrong
- Score 0 when placeholder-image usage introduces visible stretching, domination, covering, or obviously wrong region placement
- Do not treat "roughly similar" as sufficient when the rubric asks about a specific placement, size class, hierarchy, or count

4. Binary Scoring
- 1: The condition is fully met and clearly visible in the screenshots.
- 0: The condition is not met, only partially met, satisfied only by a weaker alternative, unclear, or not clearly visible.

# Output Format
Return a JSON object that mirrors the structure of the input Vision Rubrics.
For each item, provide:
- `question`
- `score` (0 or 1)
- `reason` (very brief)

Return the result in valid JSON within the markdown code block "```json" and "```" at the start and end.

Example Output Structure:
```json
{{
  "shared_rubrics": {{
    "screenshot_faithfulness": [
      {{"question": "...", "score": 1, "reason": "The main regions and relative layout are preserved."}}
    ],
    "visual_integrity": [
      {{"question": "...", "score": 0, "reason": "A large placeholder region stretches the page and disrupts the layout."}}
    ]
  }},
  "domain_specific_rubrics": {{
    "placeholder_image_normality": [
      {{"question": "...", "score": 0, "reason": "The blue placeholder block dominates the page and covers nearby content."}}
    ]
  }}
}}
```
"""
