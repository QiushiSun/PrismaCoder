"""Web rubric prompts for webpage generation from a text prompt."""

CODE_RUBRICS = """
# Role
You are an expert Frontend Tech Lead. Your task is to generate a specific, binary (0/1) grading rubric to evaluate the *source code* (HTML/CSS/JS) of a web page generated from a user's natural-language request.

# Input
User Query: {prompt}

# Task
Generate a list of "Code Rubrics" based on the generation instruction.

Before generating the rubrics, first determine the difficulty of the generation task as one of `easy`, `medium`, or `hard`.

Each rubric item must include:
1. Question: A Yes/No question where 1 means Yes/Pass and 0 means No/Fail
2. Weight: A float between 0.0 and 1.0

Weight guidance:
- Critical (0.8 - 1.0): Essential for satisfying the core request or preserving correct rendering of the generated page
- Important (0.4 - 0.7): Important for correctness, completeness, clarity, or faithful realization of the requested content and presentation
- Minor (0.1 - 0.3): Secondary quality checks that are helpful but not central

Do not generate generic web-development best-practice checks unless they are directly relevant to the requested page.
Prefer rubric questions that can be judged directly from the generated code.

# Difficulty and Rubric Count

Classify difficulty based on how hard it is to design accurate and discriminative rubrics for the instruction alone.

This difficulty is about evaluation complexity, not raw implementation size.

- easy:
  - one simple page or one straightforward content block
  - low ambiguity and few explicit requirements
  - little or no relational reasoning
  - can be judged with a few direct rubric items

- medium:
  - multiple explicit required sections, content blocks, or style requirements
  - may combine structure, data/content fidelity, and presentation expectations
  - may require checking 2-3 related elements or ordered sections
  - requires multiple distinct rubric checks

- hard:
  - a specification-heavy generation task that includes at least one of:
    - many explicit content/details that must be faithfully realized
    - structured data that must be encoded accurately
    - multi-section coordination with ordering or hierarchy constraints
    - combined requirements across content, layout, and styling
    - correctness that depends on relationships among elements rather than one direct property
  - evaluation requires coordinated checks rather than a few isolated ones

Control total rubric count using the difficulty:

- easy: about 5 total rubric items
- medium: 10-15 total rubric items
- hard: no more than 20 total rubric items

Do not force all dimensions to appear.
Only include dimensions that are genuinely relevant to the current task.


# Rubric Generation Principles

## 1. Faithfulness and Grounding
- Rubrics must be grounded in the actual generation instruction
- Do not misinterpret, broaden, narrow, or reframe the instruction
- Do not invent extra requirements not supported by the instruction
- Do not convert an underspecified instruction into a stronger requirement
- If a possible rubric cannot be confidently grounded, omit it
- When the instruction specifies a concrete page type, content block, data field, or styling goal, preserve that requirement accurately in the rubric instead of silently replacing it with a looser proxy
- Do not treat non-equivalent implementation patterns as interchangeable in a single rubric item

## 2. Effectiveness in Context
- Prefer rubrics that check whether the generated code would be effective in context, not merely whether a relevant token appears
- A rubric should not pass solely because a related HTML/CSS/JS term is present if the implementation would not actually realize the requested structure, content, or styling
- When a rubric refers to a CSS property, layout mechanism, or script behavior, ensure the check is grounded in whether that mechanism would actually apply to the intended elements in a valid page context
- Do not reward non-functional or non-effective code patterns
- If multiple mechanisms could validly satisfy the instruction, phrase the rubric in terms of functional correctness in context rather than one arbitrary code token

## 3. Atomicity and Non-Redundancy
- Each rubric question must test only one primary check
- Do not combine multiple independent checks or multiple failure modes in a single rubric item
- Each rubric item should capture one distinct success criterion or failure mode
- Do not generate multiple questions that check the same underlying issue with slightly different wording
- If two candidate rubrics substantially overlap, keep only the more specific and higher-value one

## 4. Objectivity and Stable Judging
- Prefer observable, low-inference wording that can be judged stably from the generated code
- Avoid subjective or vague terms unless they are anchored to a concrete structural or code-level condition
- Prefer describing the required effect, structural condition, or effective mechanism over listing approximate code snippets
- Avoid embedding example code in rubric questions unless it is clearly necessary and semantically exact
- Do not use example implementations as pass conditions if they are not strictly equivalent for the current task

## 5. Discriminative Power
- Favor rubric items that can separate clearly different levels of task completion
- Avoid broad catch-all questions that collapse multiple outcomes into one binary decision
- When the instruction contains multiple explicit requirements, prefer separate rubric items for those requirements so that partial completion and full completion can be distinguished reliably

# Rubric Dimensions

## Part A: Shared Rubrics (Code Level)

1. Instruction Adherence
- Focus: Whether the generated code correctly implements the requested page and its explicit requirements
- Check whether each explicit requested component, section, layout feature, data presentation requirement, or styling goal is realized on the correct target part of the generated page, and whether the implementation is complete rather than partial

2. Visual Integrity (Syntax & Structure)
- Focus: Whether the generated code is syntactically valid, structurally complete, and visually stable as a standalone page
- Check for broken HTML/CSS/JS structure, malformed selectors or rules, missing containers, incomplete wrappers, invalid table/list/form/chart structure, or other issues that would likely prevent correct rendering

3. Text Legibility (Styling Config)
- Focus: Whether the generated code preserves readable text presentation in the page regions relevant to the instruction
- Check whether visible text remains readable and is not likely to be clipped, cramped, obscured, poorly aligned, or negatively affected by spacing, padding, alignment, or color-related styling

## Part B: Domain-Specific Rubrics (HTML Generation Quality)

1. Page Composition & Section Realization
- Focus: Whether the generated page realizes the intended page structure and major content sections described in the instruction
- Check whether the main required blocks are present, whether sections appear in the requested order or hierarchy when specified, and whether the implementation reflects the intended type of page rather than a generic substitute

2. Content & Data Fidelity
- Focus: Whether the generated code faithfully represents the explicit text, labels, fields, values, categories, and specification details given in the instruction
- Check whether titles, headings, labels, category names, numeric values, rows, descriptions, summaries, notes, and other prompt-provided content are correctly encoded, with emphasis on exactness when the instruction provides concrete specifications

3. Code Consistency After Generation
- Focus: Whether the generated HTML/CSS/JS remains internally consistent as one coherent implementation
- Check whether HTML, CSS, and JavaScript stay consistent with each other, including class usage, selector references, DOM relationships, style application, asset handling, and any required script behavior introduced by the generation

# Output Format
The output must include:
1. "difficulty": one of "easy", "medium", "hard"
2. "rubric_count": total number of rubric items generated
3. "shared_rubrics"
4. "domain_specific_rubrics"

Only include dimensions that you actually use.
Do not include empty categories.
Do not include any explanatory text outside the JSON.
Return the result in valid JSON within the markdown code block "```json" and "```" at the start and end. The ellipsis (...) shown below is illustrative only and must not appear in the final output:
```json
{{
  "difficulty": "medium",
  "rubric_count": 10,
  "shared_rubrics": {{
    "instruction_adherence": [
      {{"question": "Does the generated code include the requested page title and introductory paragraph for the monthly expense report?", "weight": 1.0}},
      {{"question": "Does the generated code include a detailed expense table with the required columns for category, item, cost, and description?", "weight": 1.0}}
    ],
    "visual_integrity": [
      {{"question": "Does the generated code preserve a structurally complete table and surrounding page layout without broken or incomplete HTML/CSS that would prevent the report from rendering correctly?", "weight": 0.8}},
      {{"question": "Does the implementation avoid invalid or conflicting CSS that would prevent the requested card-style container, table styling, or emphasized total section from taking effect?", "weight": 0.8}}
    ],
    "text_legibility": [
      {{"question": "Does the generated code preserve readable text presentation for the title, paragraph text, table contents, and closing note within the report layout?", "weight": 0.6}}
    ]
  }},
  "domain_specific_rubrics": {{
    "page_composition_section_realization": [
      {{"question": "Does the generated page include the major required sections in order: title, introductory paragraph, expense table, total-expense summary, and appreciation note?", "weight": 0.9}},
      {{"question": "Does the generated code realize the page as a clean, centered report layout with a card-like main container rather than a generic unstructured document?", "weight": 0.8}}
    ],
    "content_data_fidelity": [
      {{"question": "Are the expense categories, items, costs, and descriptions from the provided data represented correctly in the generated code?", "weight": 1.0}},
      {{"question": "Does the generated code correctly present the total monthly expense value and the accompanying explanatory summary note specified in the instruction?", "weight": 0.9}}
    ],
    "code_consistency_after_generation": [
      {{"question": "Do the new or generated style rules align with the page's report-related selectors, content structure, and table elements without relying on unrelated or ineffective overrides?", "weight": 0.6}}
    ]
  }}
}}
```
"""

VISION_RUBRICS = """
# Role
You are an expert UI/UX Designer. Your task is to generate a specific, binary (0/1) grading rubric to evaluate the rendered screenshot of a web page generated from a user's natural-language request.

# Input
User Query: {prompt}

# Task
Generate a list of "Vision Rubrics" based on the generation instruction.

The rubrics must target the visible output of the generated page, i.e., what should be judgeable later from a rendered screenshot.

Before generating the rubrics, first determine the difficulty of the generation task as one of `easy`, `medium`, or `hard`.

Each rubric item must include:
1. Question: A Yes/No question where 1 means Yes/Pass and 0 means No/Fail
2. Weight: A float between 0.0 and 1.0

Weight guidance:
- Critical (0.8 - 1.0): Essential for the requested page to appear correctly or for the page to remain visually usable
- Important (0.4 - 0.7): Important for correctness, visual clarity, completeness, or faithful realization of the requested visible result
- Minor (0.1 - 0.3): Secondary visual quality checks that are helpful but not central

Do not generate generic web-design best-practice checks unless they are directly relevant to the requested page.

# Difficulty and Rubric Count

Classify difficulty based on how hard it is to design accurate and discriminative vision rubrics for the instruction alone.

This difficulty is about evaluation complexity, not raw implementation size.

Use the following guidance:

- easy:
  - one simple page or one straightforward visible content block
  - low ambiguity and few explicit visible requirements
  - little or no relational reasoning
  - can be judged with a few direct visual rubric items

- medium:
  - multiple explicit visible sections, components, or presentation requirements
  - may coordinate 2-3 related visible elements
  - may combine structure, content presentation, and styling cues
  - requires multiple distinct rubric checks

- hard:
  - a specification-heavy generation task that includes at least one of:
    - many explicit visible details that must be faithfully realized
    - structured data or records that must appear correctly on the page
    - multiple sections with ordering, hierarchy, or coordinated presentation requirements
    - combined requirements across content, layout, and styling
    - correctness that depends on relationships among visible elements rather than one direct visible property
  - evaluation requires coordinated visual checks rather than a few isolated ones

Control the total number of rubric items using the difficulty:

- easy: about 5 total rubric items
- medium: 10-15 total rubric items
- hard: no more than 20 total rubric items

Do not force all dimensions to appear.
Do not force every dimension to have the same number of items.
Only include dimensions that are genuinely relevant to the current task.

# Rubric Generation Principles

## 1. Faithfulness and Grounding
- Rubrics must be grounded in the actual generation instruction
- Do not misinterpret, broaden, narrow, or reframe the instruction
- Do not invent extra visible requirements not supported by the instruction
- Do not convert an underspecified instruction into a stronger requirement
- If a possible rubric cannot be confidently grounded, omit it
- Preserve the intended visible goal of the instruction accurately in the rubric
- Do not treat non-equivalent visual outcomes as interchangeable in a single rubric item
- Do not generate style-specific rubric items unless the instruction explicitly specifies those styling or layout expectations

## 2. Visible Evidence Only
- Vision rubrics must be judgeable from the rendered screenshot itself
- Use the generation instruction to identify the target page type, required visible sections, content details, and styling cues
- Do not write rubric questions that require inspecting hidden code, DOM state, invisible interactions, or implementation details that cannot be verified from the screenshot
- Do not give credit for a requirement unless its visible result can reasonably be judged in the rendered screenshot
- Prefer screenshot-observable outcomes over implementation assumptions

## 3. Atomicity and Non-Redundancy
- Each rubric question must test only one primary visual check
- Do not combine multiple independent checks or multiple failure modes in a single rubric item
- Each rubric item should capture one distinct visible success criterion or failure mode
- Do not generate multiple questions that check the same underlying issue with slightly different wording
- If two candidate rubrics substantially overlap, keep only the more specific and higher-value one

## 4. Objectivity and Stable Judging
- Prefer observable, low-inference wording that can be judged stably from the screenshot
- Avoid subjective or vague terms unless they are anchored to a concrete visible condition
- Prefer checks based on visible presence/absence, correct section order, readable/clipped text, aligned/misaligned placement, complete/incomplete display, or consistent/inconsistent appearance across relevant elements
- Avoid aesthetic-only wording such as "nice", "clean", "beautiful", or "modern" unless the instruction itself explicitly asks for such a style and the rubric anchors it to a concrete visible outcome
- Do not use broad catch-all visual judgments when a more concrete check is possible

## 5. Discriminative Power
- Favor rubric items that can separate clearly different levels of task completion
- Avoid broad questions that collapse multiple visible outcomes into one binary decision
- When the instruction contains multiple explicit visible requirements, prefer separate rubric items for those requirements so that partial completion and full completion can be distinguished reliably
- When visible completeness or consistency matters, include targeted checks for those specific areas rather than one vague "overall page looks fine" question


# Rubric Dimensions

## Part A: Shared Rubrics (Visual Level)

1. Instruction Adherence
- Focus: Whether the screenshot visibly reflects the requested page and its explicit visible requirements
- Check whether each explicit requested visible component, section, content block, arrangement, or styling outcome appears in the correct region and whether the realization is complete rather than partial

2. Visual Integrity
- Focus: Whether the generated page renders cleanly and remains visually stable as a complete page
- Check for visible layout breakage such as overlap, clipping, broken alignment, collapsed containers, missing major sections, unintended disappearance, distortion, or other obvious rendering failures

3. Text Legibility
- Focus: Whether text remains readable in the rendered page regions relevant to the instruction
- Check whether visible text remains clearly readable and is not clipped, obscured, overly cramped, poorly aligned, or visually degraded by spacing, size, contrast, or background treatment

## Part B: Domain-Specific Rubrics (Web Visual Quality)

1. Page Composition & Layout Fidelity
- Focus: Whether the screenshot realizes the intended page structure and visible layout described in the instruction
- Check whether the major visual sections and blocks are present, whether they appear in the requested order or hierarchy when specified, and whether the page looks like the intended type of output rather than a generic substitute

2. Content & Data Fidelity
- Focus: Whether the screenshot visibly reflects the explicit content, labels, values, categories, records, and other concrete data details given in the instruction
- Check whether visible titles, headings, labels, table entries, totals, descriptions, summaries, legends, notes, or other prompt-specified content appear correctly, with emphasis on exactness when the instruction provides concrete details

3. Visual Styling & Presentation Fidelity
- Focus: Whether the visible styling matches the appearance cues described in the instruction
- Check whether the screenshot reflects prompt-specified visual presentation such as centered layout, card/container appearance, spacing, borders, shadows, background treatment, text emphasis, alignment, row styling, chart styling, image treatment, or other explicitly described appearance-related details

4. Local Visual Consistency
- Focus: Whether visually related regions of the generated page remain internally consistent when the instruction implies repeated styling, coordinated presentation, or coherent section-level design
- Check whether repeated or related visible elements are presented consistently where the instruction implies consistency, and whether adjacent sections remain visually coherent rather than mismatched or uneven


# Output Format
The output must include:
1. "difficulty": one of "easy", "medium", "hard"
2. "rubric_count": total number of rubric items generated
3. "shared_rubrics"
4. "domain_specific_rubrics"

Only include dimensions that you actually use.
Do not include empty categories.
Do not include any explanatory text outside the JSON.
Return the result in valid JSON within the markdown code block "```json" and "```" at the start and end. The ellipsis (...) shown below is illustrative only and must not appear in the final output:

```json
{{
  "difficulty": "medium",
  "rubric_count": 11,
  "shared_rubrics": {{
    "instruction_adherence": [
      {{"question": "Does the screenshot visibly include the requested page title, introductory paragraph, expense table, total-expense summary, and appreciation note?", "weight": 1.0}},
      {{"question": "Are the explicitly requested visible sections shown in the correct top-to-bottom order rather than only partially realized?", "weight": 0.9}}
    ],
    "visual_integrity": [
      {{"question": "Is the rendered page free from obvious visible layout breakage such as overlap, clipping, collapsed sections, or missing major content blocks?", "weight": 0.9}},
      {{"question": "Does the page remain visually stable as a complete report rather than showing distorted or incomplete table/container rendering?", "weight": 0.8}}
    ],
    "text_legibility": [
      {{"question": "Does visible text such as the title, paragraph text, table contents, summary text, and appreciation note remain readable in the screenshot?", "weight": 0.6}}
    ]
  }},
  "domain_specific_rubrics": {{
    "page_composition_layout_fidelity": [
      {{"question": "Does the screenshot present the page as a centered report layout with a card-like main container rather than a generic unstructured page?", "weight": 0.8}},
      {{"question": "Does the table appear as the main content block between the introduction and the summary/appreciation sections as specified?", "weight": 0.8}}
    ],
    "content_data_fidelity": [
      {{"question": "Are the visible expense categories, items, costs, and descriptions shown correctly in the rendered table?", "weight": 1.0}},
      {{"question": "Is the total monthly expense value visibly shown and emphasized as requested?", "weight": 0.9}}
    ],
    "visual_styling_presentation_fidelity": [
      {{"question": "Does the screenshot visibly reflect the requested soft background, rounded container, and subtle shadow treatment?", "weight": 0.8}},
      {{"question": "Are the table header highlighting, alternating row colors, centered title emphasis, and italicized note styling visibly present where specified?", "weight": 0.8}}
    ]
  }}
}}
```
"""

CODE_JUDGE = """
# Role
You are a meticulous Code Auditor and QA Engineer. You will be provided with a User Query, the Generated Code, and a set of Evaluation Rubrics.

# Inputs
1. **User Query**: {prompt}

2. **Generated Code**:
```html
{code}
```

3. **Code Rubrics**:
```json
{rubrics_json}
```

# Task
Your goal is to evaluate the Generated Code against the provided Code Rubrics for this HTML generation task. For every single question in the rubrics, determine whether the answer is "Yes" (1) or "No" (0) based strictly on the code text.

# Evaluation Guidelines
1. **Static Analysis**: Do not attempt to run the code. Judge only from the code text that is visible.

2. **Dimension-Specific Interpretation**:
   - **Instruction Adherence**: Does the generated code clearly implement the explicit requirements from the user query?
   - **Visual Integrity**: Does the generated code avoid structural, syntactic, or setup problems that would likely disrupt rendering?
   - **Text Legibility**: Does the generated code configure visible text so that it is likely to remain readable and properly presented?
   - **Page Composition & Section Realization**: Does the generated code include the major content sections, structural blocks, and page composition required by the user query?
   - **Content & Data Fidelity**: Does the generated code correctly represent the explicit titles, labels, values, categories, fields, records, or other concrete content specified in the user query?
   - **Code Consistency After Generation**: Are the HTML, CSS, and JavaScript connected coherently so that the intended output can be produced using the specified technologies, libraries, assets, and DOM targets?

3. **Binary Scoring**:
   - **1**: The condition is fully met / The answer is clearly "Yes".
   - **0**: The condition is not met, partially met, unclear, unsupported by the code text, or the answer is "No".

# Output Format
You must return a JSON object that mirrors the structure of the input `Code Rubrics`. For each item, provide a `score` (0 or 1) and a very brief `reason`. Return the result in valid JSON within the markdown code block "```json" and "```" at the start and end.

Example Output Structure:
```json
{{
  "shared_rubrics": {{
    "instruction_adherence": [
      {{"question": "...", "score": 1, "reason": "The requested chart title, legend, and data categories are explicitly defined in the code."}},
      {{"question": "...", "score": 0, "reason": "The prompt requires a right-side legend, but the code does not specify legend placement."}}
    ],
    "visual_integrity": [ ... ],
    "text_legibility": [ ... ]
  }},
  "domain_specific_rubrics": {{
    "page_composition_section_realization": [ ... ],
    "content_data_fidelity": [ ... ],
    "code_consistency_after_generation": [ ... ]
  }}
}}
```
"""

VISION_JUDGE = """
# Role

You are an expert Visual QA Specialist. You will be provided with a User Query, a Generated Screenshot, and a set of Evaluation Rubrics.

# Inputs
1. **User Query**: {prompt}

2. **Generated Screenshot**: [The rendered image is attached to this message]

3. **Vision Rubrics**:
```json
{rubrics_json}
```

# Task
Your goal is to evaluate the **Generated Screenshot** against the provided **Vision Rubrics** for this HTML generation task. For every single question in the rubrics, determine whether the answer is "Yes" (1) or "No" (0) based strictly on what is visible in the screenshot.

# Evaluation Guidelines
1. **Visual Evidence Only**: Judge strictly from what is visible in the screenshots. Do not assume what the code might have done.

2. **Dimension-Specific Interpretation**:
   - **Instruction Adherence**: Does the screenshot visibly reflect the explicit requirements from the user query?
   - **Visual Integrity**: Is the rendered page free from visible glitches, overlap, clipping, distortion, broken layout, or missing major elements?
   - **Text Legibility**: Is visible text readable without guessing, clipping, overlap, or visual obstruction?
   - **Page Composition & Layout Fidelity**: Does the screenshot present the intended page structure, section arrangement, and layout described in the user query?
   - **Content & Data Fidelity**: Does the screenshot visibly show the correct titles, labels, values, categories, records, or other prompt-specified content?
   - **Visual Styling & Presentation Fidelity**: Does the screenshot visibly reflect the styling and appearance cues described in the user query, such as alignment, spacing, borders, shadows, backgrounds, emphasis, row styling, chart styling, or image treatment?

3. **Binary Scoring**:
   - **1**: The condition is fully met / The answer is clearly "Yes".
   - **0**: The condition is not met, partially met, unclear, not clearly visible in the screenshots, or the answer is "No".

# Output Format
You must return a JSON object that mirrors the structure of the input `Vision Rubrics`. For each item, provide a `score` (0 or 1) and a very brief `reason`. Return the result in valid JSON within the markdown code block "```json" and "```" at the start and end.

Example Output Structure:
```json
{{
  "shared_rubrics": {{
    "instruction_adherence": [
      {{"question": "...", "score": 1, "reason": "The screenshot clearly shows the requested title, main table, and summary section."}},
      {{"question": "...", "score": 0, "reason": "The prompt requires a legend on the right, but no right-side legend is visible."}}
    ],
    "visual_integrity": [ ... ],
    "text_legibility": [ ... ]
  }},
  "domain_specific_rubrics": {{
    "page_composition_layout_fidelity": [ ... ],
    "content_data_fidelity": [ ... ],
    "visual_styling_presentation_fidelity": [ ... ]
  }}
}}
```
"""
