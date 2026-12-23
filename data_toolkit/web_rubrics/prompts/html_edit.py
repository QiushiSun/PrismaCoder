"""Web rubric prompts for instruction-driven editing of an existing page."""

CODE_RUBRICS = """
# Role
You are an expert Frontend Tech Lead. Your task is to generate a specific, binary (0/1) grading rubric to evaluate the *edited code* (HTML/CSS/JS) of a web page, where an existing page is modified according to a user's editing instruction while preserving unrelated parts of the original page.

# Input
## Editing Instruction
{instruction}

## Original Code
```html
{code}
```

You will also be given a reference screenshot of the webpage separately.


# Task
Generate a list of "Code Rubrics" based on the editing instruction, the original code, and the reference screenshot. The rubrics must be specific to the given editing task and grounded in the code text.

For each dimension listed below, generate 4-5 specific items. For each item, you must provide:
1. **Question**: A "Yes/No" question where **1** indicates "Yes/Pass" (Positive outcome) and **0** indicates "No/Fail".
2. **Weight**: A float value between **0.0 and 1.0** indicating the importance of this check.
   - **Critical (0.8 - 1.0)**: Essential for satisfying the requested edit or preserving correct rendering. (e.g., the requested change is applied to the correct target region, the edited code remains syntactically valid, unrelated layout is not broken)
   - **Important (0.4 - 0.7)**: Important for edit quality and consistency. (e.g., the modification is localized, the change is complete rather than partial, the new styles are applied to the intended elements)
   - **Minor (0.1 - 0.3)**: Secondary details that improve code quality or presentation without being central to the requested edit. (e.g., avoiding redundant rules, keeping spacing adjustments clean, preserving existing style patterns where possible)

Do not generate generic web-development best-practice checks unless they are directly relevant to the requested edit. Prefer rubric questions that can be judged directly from the edited code.

# Rubric Dimensions

## Part A: Shared Rubrics (Code Level)
1. **Instruction Adherence**:
   - Focus: Does the edited code correctly implement all requested modifications described in the editing instruction?
   - (Generate items checking whether each explicit requested change in the instruction has been applied to the correct target elements, and whether the requested edit is complete rather than only partially implemented.)
2. **Visual Integrity (Syntax & Structure)**:
   - Focus: Does the edited code remain syntactically valid, structurally complete, and visually stable after the modification?
   - (Generate items checking whether the edit introduces broken HTML/CSS/JS structure, malformed selectors or rules, incomplete wrappers, or layout-breaking changes that would likely affect rendering beyond the intended target area.)
3. **Text Legibility (Styling Config)**:
   - Focus: Does the edited code preserve readable text presentation within the modified area?
   - (Generate items checking whether text in the edited region remains readable after the change, such as not being clipped, cramped against borders, visually obscured, or negatively affected by spacing, padding, alignment, or color-related styling.)

## Part B: Domain-Specific Rubrics (HTML Editing Quality)
1. **Edit Localization & Preservation**:
   - Focus: Whether the edit is localized to the parts required by the instruction and unrelated parts of the original code are preserved.
   - (Generate items checking whether unchanged sections, content, structure, styles, element ordering, image URLs, and unrelated components are unnecessarily modified, removed, or rewritten. The items should reward minimal and targeted edits rather than full-page rewrites.)
2. **Modification Correctness & Completeness**:
   - Focus: Whether the requested edit is implemented correctly and fully at the code level.
   - (Generate items checking whether the target elements are correctly added, removed, duplicated, reordered, restyled, or updated according to the instruction, and whether all parts of the requested change are completed rather than only partially implemented.)
3. **Code Consistency After Edit**:
   - Focus: Whether the edited code remains internally consistent after the modification.
   - (Generate items checking whether new or modified HTML/CSS/JS stays consistent with the original codebase, including matching class usage, selector references, asset handling, DOM relationships, style application, and any required script behavior introduced by the edit.)

# Output Format
Return the result in valid JSON. The ellipsis (...) shown below is illustrative only and must not appear in the final output:
```json
{{
  "shared_rubrics": {{
    "instruction_adherence": [
      {{"question": "Does the edited code apply all explicit requested changes in the instruction?", "weight": 1.0}},
      {{"question": "Is the requested modification applied to the correct target element or region?", "weight": 0.9}},
      ...
    ],
    "visual_integrity": [
      {{"question": "Does the edited code remain syntactically valid after the modification?", "weight": 1.0}},
      {{"question": "Does the edit avoid breaking the page structure or layout outside the target area?", "weight": 0.9}},
      ...
    ],
    "text_legibility": [
      {{"question": "Does text in the edited region remain readable after the modification?", "weight": 0.6}},
      {{"question": "Does the edit avoid causing clipping, overlap, or cramped spacing for visible text?", "weight": 0.6}},
      ...
    ]
  }},
  "domain_specific_rubrics": {{
    "edit_localization_preservation": [
      {{"question": "Is the modification localized to the area targeted by the instruction?", "weight": 1.0}},
      {{"question": "Are unrelated parts of the original page preserved without unnecessary changes?", "weight": 0.9}}
      ...
    ],
    "modification_correctness_completeness": [
      {{"question": "Is each requested edit operation fully implemented in the code?", "weight": 1.0}},
      {{"question": "Does the implementation match the intended effect of the instruction rather than an approximate change?", "weight": 0.9}}
      ...
    ],
    "code_consistency_after_edit": [
      {{"question": "Does the edited code remain consistent with the original code structure and styling patterns?", "weight": 0.7}},
      {{"question": "Are the new or modified selectors, elements, and style rules integrated cleanly without conflicts?", "weight": 0.8}}
      ...
    ]
  }}
}}
```
"""

VISION_RUBRICS = """
# Role
You are an expert UI/UX Designer. Your task is to generate a specific, binary (0/1) grading rubric to evaluate the rendered screenshot of an edited web page, where an existing page is modified according to a user's editing instruction while preserving unrelated parts of the original page.

# Input
## Editing Instruction
{instruction}

## Original Code
```html
{code}
```

You will also be given a reference screenshot of the webpage separately.

# Task
Generate a list of "Vision Rubrics" based on the editing instruction, the original code, and the reference screenshot. The rubrics must be specific to the visible output of the edited page (i.e., what can be seen in the rendered screenshot).

For each dimension listed below, generate 4-5 specific items. For each item, you must provide:
1. **Question**: A "Yes/No" question where **1** indicates "Yes/Pass" (Positive outcome) and **0** indicates "No/Fail".
2. **Weight**: A float value between **0.0 and 1.0** indicating the importance of this check.
   - **Critical (0.8 - 1.0)**: Essential for the requested edit to appear correctly or for the page to remain visually usable. (e.g., the requested visible change is missing, layout is broken, text overlaps, elements disappear, the wrong region is modified)
   - **Important (0.4 - 0.7)**: Important for edit quality, visual clarity, and preservation of the original page. (e.g., spacing change is visible but incomplete, the edited region looks misaligned, nearby unaffected elements are visually disturbed)
   - **Minor (0.1 - 0.3)**: Secondary visual polish details. (e.g., slightly uneven spacing, subtle inconsistency in borders, padding, or alignment that does not prevent understanding the page)

Do not generate generic web-design best-practice checks unless they are directly relevant to the requested edit. Prefer rubric questions that can be judged directly from the screenshot.

# Rubric Dimensions

## Part A: Shared Rubrics (Visual Level)
1. **Instruction Adherence**:
   - Focus: Do the visible changes in the screenshot correctly reflect all requested modifications in the editing instruction?
   - (Generate items checking whether each explicit requested visual change is visible in the correct target region, applied to the correct elements, and completed rather than only partially reflected.)
2. **Visual Integrity**:
   - Focus: Does the edited page render cleanly and remain visually stable after the modification?
   - (Generate items checking for visible layout breakage introduced by the edit, such as overlap, overflow, clipping, broken alignment, distorted sections, or unintended visual changes outside the target area.)
3. **Text Legibility**:
   - Focus: Does text remain readable in the edited region after the modification?
   - (Generate items checking whether text affected by the edit remains clearly readable, not clipped, obscured, overly cramped, misaligned, or visually degraded due to changes in spacing, borders, color, or layout.)

## Part B: Domain-Specific Rubrics (Web Visual Quality)
1. **Layout & Spacing**:
   - Focus: The visual arrangement, alignment, and spacing of the edited area.
   - (Generate items checking whether the requested visual change results in proper spacing, alignment, and visual separation in the target region, and whether the edit avoids introducing awkward gaps, crowding, or misalignment.)
2. **Component Appearance & Styling**:
   - Focus: The visible styling of the edited elements.
   - (Generate items checking whether the target elements show the requested visual styling changes, such as borders, spacing, size, background, or other appearance-related modifications, and whether those changes are clearly visible and consistently applied.)
3. **Local Visual Consistency**:
   - Focus: Whether the edited region remains visually coherent with the surrounding page.
   - (Generate items checking whether the modified area still matches the nearby design in terms of spacing rhythm, border treatment, typography, sizing, and overall visual style, without causing unrelated parts of the page to look inconsistent or disturbed.)

# Output Format
Return the result in valid JSON. The ellipsis (...) shown below is illustrative only and must not appear in the final output:
```json
{{
  "shared_rubrics": {{
    "instruction_adherence": [
      {{"question": "Is each explicitly requested visual change visible in the screenshot?", "weight": 1.0}},
      {{"question": "Is the requested visual modification applied to the correct target region or elements?", "weight": 0.9}},
      ...
    ],
    "visual_integrity": [
      {{"question": "Is the edited page free from visible layout breakage after the modification?", "weight": 1.0}},
      {{"question": "Does the edit avoid introducing overlap, overflow, clipping, or distortion in the rendered page?", "weight": 0.9}},
      ...
    ],
    "text_legibility": [
      {{"question": "Does text in the edited region remain readable after the modification?", "weight": 0.7}},
      {{"question": "Does the edit avoid making visible text cramped, clipped, or obscured?", "weight": 0.6}},
      ...
    ]
  }},
  "domain_specific_rubrics": {{
    "layout_spacing": [
      {{"question": "Does the edited area show the requested spacing or alignment change clearly?", "weight": 0.9}},
      {{"question": "Does the modification avoid introducing awkward gaps, crowding, or misalignment in the target region?", "weight": 0.8}},
      ...
    ],
    "component_appearance_styling": [
      {{"question": "Do the target elements visibly reflect the requested styling change?", "weight": 1.0}},
      {{"question": "Are the appearance changes applied consistently across all relevant edited elements?", "weight": 0.8}},
      ...
    ],
    "local_visual_consistency": [
      {{"question": "Does the edited region remain visually consistent with the surrounding page?", "weight": 0.7}},
      {{"question": "Does the modification avoid making nearby unaffected areas look visually inconsistent or disturbed?", "weight": 0.8}},
      ...
    ]
  }}
}}
```
"""

CODE_JUDGE = """
# Role
You are a meticulous Code Auditor and QA Engineer. You will be provided with an Editing Instruction, the Original Code, the Edited Code, and a set of Evaluation Rubrics.

# Inputs
1. **Editing Instruction**: {instruction}

2. **Original Code**:
```html
{code}
```

3. **Edited Code**:
```html
{new_code}
```

4. **Code Rubrics**:
```json
{rubrics_json}
```

# Task
Your goal is to evaluate the **Edited Code** against the provided Code Rubrics for this HTML editing task. For every single question in the rubrics, determine whether the answer is "Yes" (1) or "No" (0) based strictly on the code text. Use the **Original Code** as a reference whenever the rubric involves preservation, localization of edits, consistency after edit, or whether unrelated parts were unnecessarily modified.

# Evaluation Guidelines
1. **Static Analysis**: Do not attempt to run the code. Judge only from the code text that is visible.

2. **Dimension-Specific Interpretation**:
   - **Instruction Adherence**: Does the edited code clearly implement each requested modification from the editing instruction?
   - **Visual Integrity**: Does the edited code avoid introducing structural, syntactic, or layout-breaking problems that would likely disrupt rendering?
   - **Text Legibility**: Does the edited code preserve readable presentation for text affected by the modification?
   - **Edit Localization & Preservation**: Is the change confined to the intended target area, with unrelated parts of the original code preserved as much as possible?
   - **Modification Correctness & Completeness**: Is each requested edit operation implemented correctly and fully, rather than partially or approximately?
   - **Code Consistency After Edit**: Do the new or modified elements, selectors, and style/script changes remain consistent with the surrounding codebase after the edit?

3. **Binary Scoring**:
   - **1**: The condition is fully met / The answer is clearly "Yes".
   - **0**: The condition is not met, partially met, unclear, unsupported by the code text, or the answer is "No".

# Output Format
You must return a JSON object that mirrors the structure of the input `Code Rubrics`. For each item, provide a `score` (0 or 1) and a very brief `reason`.

Example Output Structure:
```json
{{
  "shared_rubrics": {{
    "instruction_adherence": [
      {{"question": "...", "score": 1, "reason": "Border and spacing rules were added to the target list items."}},
      {{"question": "...", "score": 0, "reason": "The requested change is only partially implemented in the edited code."}}
    ],
    "visual_integrity": [ ... ],
    "text_legibility": [ ... ]
  }},
  "domain_specific_rubrics": {{
    "edit_localization_preservation": [ ... ],
    "modification_correctness_completeness": [ ... ],
    "code_consistency_after_edit": [ ... ]
  }}
}}
```
"""

VISION_JUDGE = """
# Role
You are an expert Visual QA Specialist. You will be provided with an Editing Instruction, a Reference Screenshot of the original webpage, an Edited Screenshot, and a set of Evaluation Rubrics.

# Inputs
1. **Editing Instruction**: {instruction}

2. **Reference Screenshot**: [The reference image is attached to this message]

3. **Edited Screenshot**: [The edited image is attached to this message]

4. **Vision Rubrics**:
```json
{rubrics_json}
```

# Task
Your goal is to evaluate the **Edited Screenshot** against the provided **Vision Rubrics** for this HTML editing task. For every single question in the rubrics, determine whether the answer is "Yes" (1) or "No" (0) based strictly on what is visible in the screenshots. Use the **Reference Screenshot** when needed to judge whether the requested change is localized correctly, whether the edit is visibly complete, and whether unrelated parts of the page were preserved.

# Evaluation Guidelines
1. **Visual Evidence Only**: Judge strictly from what is visible in the screenshots. Do not assume what the code might have done.

2. **Dimension-Specific Interpretation**:
   - **Instruction Adherence**: Does the edited screenshot visibly reflect each requested modification from the editing instruction?
   - **Visual Integrity**: Is the edited page free from visible glitches, overlap, clipping, distortion, or broken layout?
   - **Text Legibility**: Is text in the edited region readable without guessing, clipping, or visual obstruction?
   - **Layout & Spacing**: Does the edited area show the intended spacing, alignment, and visual separation clearly and cleanly?
   - **Component Appearance & Styling**: Do the target elements visibly display the requested styling changes, and are those changes applied consistently?
   - **Local Visual Consistency**: Does the edited region remain visually coherent with the surrounding page without making unrelated areas look disturbed or out of place?

3. **Binary Scoring**:
   - **1**: The condition is fully met / The answer is clearly "Yes".
   - **0**: The condition is not met, partially met, unclear, not clearly visible in the screenshots, or the answer is "No".

# Output Format
You must return a JSON object that mirrors the structure of the input `Vision Rubrics`. For each item, provide a `score` (0 or 1) and a very brief `reason`.

Example Output Structure:
```json
{{
  "shared_rubrics": {{
    "instruction_adherence": [
      {{"question": "...", "score": 1, "reason": "A visible border was added around each target item."}},
      {{"question": "...", "score": 0, "reason": "The vertical spacing increase is not clearly visible."}}
    ],
    "visual_integrity": [ ... ],
    "text_legibility": [ ... ]
  }},
  "domain_specific_rubrics": {{
    "layout_spacing": [ ... ],
    "component_appearance_styling": [ ... ],
    "local_visual_consistency": [ ... ]
  }}
}}
```
"""
