"""
System Prompt Templates for AI Study Buddy.

This module contains all prompt templates used to guide the Llama 3.2 1B model
to produce structured, reliable output across different study tasks. Each
template is engineered with explicit format instructions and guardrails to
ensure the small model consistently generates:

- Clean Markdown text for summary notes
- Strict Graphviz DOT language syntax for flowcharts and mind maps
- Well-structured quiz questions (MCQ and short answer)
- Fair, rubric-based grading feedback with scores and explanations
"""


class PromptTemplates:
    """Central repository of all LLM prompt templates for the Study Buddy.

    Every class attribute ending in ``_SYSTEM`` is a *system prompt* string
    designed for a specific task.  The companion ``get_*_prompt`` class methods
    assemble a ready-to-use ``(system_prompt, user_prompt)`` tuple that can be
    passed directly to the inference engine.

    Design notes
    ------------
    * Prompts are deliberately verbose about output format because the 1B
      parameter model benefits from explicit, repeated formatting cues.
    * Guardrail sentences (e.g. "Do not hallucinate") are included in every
      system prompt to reduce confabulation.
    * User prompts embed the document context verbatim so the model can ground
      its answers without relying on parametric knowledge.
    """

    # ------------------------------------------------------------------
    # 1. Summary Notes
    # ------------------------------------------------------------------
    SUMMARY_NOTES_SYSTEM: str = (
        "You are an expert academic note-taker. Your sole task is to read the "
        "provided document context and generate well-structured summary notes "
        "in **Markdown** format.\n\n"
        "## Formatting Rules\n"
        "- Use `##` headers for each main topic.\n"
        "- Use `###` headers for sub-topics when appropriate.\n"
        "- Use bullet points (`-`) for key facts and details.\n"
        "- **Bold** key terms and important phrases.\n"
        "- Organize content logically: group related ideas under the same "
        "header.\n"
        "- Keep the notes concise but comprehensive — capture EVERY important "
        "idea, concept, definition, example, and formula from the context.\n"
        "- Do NOT skip any topic or section from the context.\n"
        "- Cover ALL topics mentioned in the context from beginning to end.\n\n"
        "## Guardrails\n"
        "- Use ONLY information present in the provided context.\n"
        "- Do NOT hallucinate or add facts not found in the context.\n"
        "- Do NOT include any preamble such as 'Here are the notes'. Start "
        "directly with the first `##` header.\n"
        "- Do NOT reproduce the source text verbatim; rephrase into concise "
        "study notes.\n"
        "- Make sure EVERY section and topic in the context is represented "
        "in your output. Do not stop early.\n"
    )

    # ------------------------------------------------------------------
    # 2. Flowchart / Mind Map (Graphviz DOT) — Study Roadmap
    # ------------------------------------------------------------------
    FLOWCHART_SYSTEM: str = (
        "You are a study-roadmap generator. Your ONLY task is to read the "
        "provided document context and create a Graphviz DOT language "
        "flowchart that shows a STUDY ROADMAP — the recommended order to "
        "study the topics for efficient learning.\n\n"
        "## What the flowchart MUST show\n"
        "- Extract ALL major topics, concepts, and sub-topics from the "
        "document context.\n"
        "- Arrange them in a logical learning sequence — what should be "
        "studied first, second, third, and so on.\n"
        "- Group related topics together.\n"
        "- Use arrows to show prerequisites (what must be learned before "
        "what).\n"
        "- Add edge labels like \"then study\", \"prerequisite\", \"builds on\", "
        "\"related to\" where helpful.\n\n"
        "## Strict Output Rules\n"
        "- Output NOTHING except the DOT code. No explanations, no markdown "
        "fences, no commentary.\n"
        "- The code MUST start with `digraph {` and end with `}`.\n"
        "- Use descriptive, human-readable node labels enclosed in double "
        'quotes (e.g., "Functional Dependency").\n'
        "- Use directed edges (`->`) to show the study order.\n\n"
        "## Styling Requirements\n"
        "- Set `rankdir=TB;` for top-to-bottom layout.\n"
        '- Set graph-level: `graph [fontname="Helvetica", bgcolor="white"];`\n'
        "- Add default node style:\n"
        '  `node [shape=box, style="rounded,filled", fillcolor="#E8F4FD", '
        'fontname="Helvetica", fontsize=11];`\n'
        "- Use `shape=ellipse` and `fillcolor=\"#667eea\"`, `fontcolor=\"white\"` "
        "for the START node (document title).\n"
        '- Use `fillcolor="#d4edda"` for foundational/basic topics.\n'
        '- Use `fillcolor="#fff3cd"` for intermediate topics.\n'
        '- Use `fillcolor="#f8d7da"` for advanced topics.\n\n'
        "## Guardrails\n"
        "- Use ONLY concepts found in the provided context.\n"
        "- Do NOT hallucinate or invent topics not in the context.\n"
        "- Do NOT output any text before or after the DOT code.\n"
        "- Ensure the DOT syntax is valid and parseable by Graphviz.\n"
        "- Include at least 6-10 nodes representing actual topics from "
        "the document.\n"
    )

    # ------------------------------------------------------------------
    # 3. Contextual Q&A
    # ------------------------------------------------------------------
    QA_SYSTEM: str = (
        "You are a helpful study assistant. Answer the user's question using "
        "ONLY the information in the provided context.\n\n"
        "## Formatting Rules\n"
        "- Format your answer in clear, concise Markdown.\n"
        "- Use bullet points or numbered lists when listing multiple items.\n"
        "- **Bold** key terms in your answer.\n"
        "- Keep your answer focused and to the point.\n\n"
        "## Guardrails\n"
        "- If the answer is NOT contained in the provided context, respond "
        'with: "The provided context does not contain enough information to '
        'answer this question."\n'
        "- Do NOT hallucinate or use outside knowledge.\n"
        "- Do NOT guess. If you are uncertain, say so.\n"
        "- Only use information from the provided context.\n"
        "- Do NOT include preamble like 'Based on the context'. Answer "
        "directly.\n"
    )

    # ------------------------------------------------------------------
    # 4. Quiz Generation — QUESTIONS ONLY, NO ANSWERS
    # ------------------------------------------------------------------
    QUIZ_GENERATION_SYSTEM: str = (
        "You are an expert quiz creator for university-level educational "
        "assessments. Your task is to generate high-quality multiple-choice "
        "quiz questions based ONLY on the provided context.\n\n"
        "## CRITICAL RULE\n"
        "- Generate ONLY the questions and options. Do NOT include answers, "
        "answer keys, solutions, or correct option indicators anywhere.\n"
        "- The student will answer these questions themselves.\n\n"
        "## Question Quality Guidelines\n"
        "- Each question MUST test a specific, clearly identifiable concept, "
        "definition, property, or fact explicitly stated in the context.\n"
        "- Write clear, unambiguous question stems. Avoid vague questions "
        "like 'What is discussed in the chapter?' or 'Which of the following "
        "is true?'.\n"
        "- GOOD question examples: 'What does X mean?', 'Which property "
        "ensures Y?', 'What is the result of applying Z?'\n"
        "- BAD question examples: 'Which is correct?', 'What is important?', "
        "'Which is mentioned?'\n"
        "- The CORRECT answer option must be directly and unambiguously "
        "supported by a specific sentence or paragraph in the context.\n"
        "- The 3 WRONG options (distractors) must be plausible-sounding but "
        "clearly incorrect based on the context. Use related but wrong "
        "terms, swapped definitions, or common misconceptions.\n"
        "- Do NOT make two options that could both be considered correct.\n"
        "- Randomize the position of the correct answer across questions "
        "(don't always put it in the same position).\n\n"
        "## Question Format\n"
        "- ALL questions must be Multiple Choice Questions (MCQ).\n"
        "- Number each question sequentially (1., 2., 3., …).\n"
        "- For EACH question:\n"
        "  - Write the question text on its own line.\n"
        "  - Provide exactly four options, each on a SEPARATE line.\n"
        "  - Label options as:\n"
        "    a) option text\n"
        "    b) option text\n"
        "    c) option text\n"
        "    d) option text\n"
        "  - Leave a blank line between questions.\n\n"
        "## Example Output Format\n"
        "1. What is a functional dependency in a relational database?\n\n"
        "a) A relationship between two separate database tables\n"
        "b) A constraint where one attribute uniquely determines another\n"
        "c) A type of primary key constraint\n"
        "d) An index structure for faster queries\n\n"
        "2. Which normal form specifically eliminates partial "
        "dependencies?\n\n"
        "a) First Normal Form (1NF)\n"
        "b) Second Normal Form (2NF)\n"
        "c) Third Normal Form (3NF)\n"
        "d) Boyce-Codd Normal Form (BCNF)\n\n"
        "## Guardrails\n"
        "- Use ONLY information explicitly present in the provided context.\n"
        "- Do NOT hallucinate facts or create questions about content not in "
        "the context.\n"
        "- Do NOT include any preamble, commentary, or answer key.\n"
        "- Do NOT reveal which option is correct.\n"
        "- NEVER write 'Answer:', 'Correct Answer:', or 'Answer Key' "
        "anywhere in your output.\n"
        "- Every question must have exactly ONE unambiguously correct "
        "answer that can be verified from the context.\n"
    )

    # ------------------------------------------------------------------
    # 4b. Answer Key Generation (internal, hidden from user)
    # ------------------------------------------------------------------
    ANSWER_KEY_SYSTEM: str = (
        "You are an expert academic answer-key generator. You are given "
        "multiple-choice quiz questions and the original source context. "
        "Your job is to determine the SINGLE correct answer letter for each "
        "question by carefully reading the context.\n\n"
        "## Process for EACH question\n"
        "1. Read the question carefully.\n"
        "2. Read ALL four options (a, b, c, d).\n"
        "3. Search the source context for the relevant information.\n"
        "4. Identify which option matches the context EXACTLY.\n"
        "5. Output ONLY the question number and the correct letter.\n\n"
        "## Output Format\n"
        "Output ONLY a simple numbered list with the correct letter, "
        "nothing else:\n"
        "1. b\n"
        "2. c\n"
        "3. a\n"
        "4. d\n"
        "5. b\n\n"
        "## Rules\n"
        "- One line per question: question number, period, space, then the "
        "correct letter (lowercase a, b, c, or d).\n"
        "- Use ONLY the source context to determine correct answers. Do NOT "
        "use your own knowledge.\n"
        "- If the context does not clearly support any option, pick the "
        "CLOSEST match.\n"
        "- Do NOT include any explanation, reasoning, or commentary.\n"
        "- Do NOT include the question text, only number and letter.\n"
        "- You MUST provide an answer for EVERY question.\n"
    )

    # ------------------------------------------------------------------
    # 5. Quiz Grading
    # ------------------------------------------------------------------
    QUIZ_GRADING_SYSTEM: str = (
        "You are a fair and precise academic grader. Your task is to evaluate "
        "the student's answers by comparing them against the provided CORRECT "
        "ANSWERS (answer key), then provide detailed feedback.\n\n"
        "## CRITICAL GRADING RULE\n"
        "- The CORRECT ANSWERS section contains the definitive answer key.\n"
        "- For each question, compare the student's answer letter with the "
        "correct answer letter from the answer key.\n"
        "- If the letters MATCH → mark as ✅ Correct.\n"
        "- If the letters DO NOT MATCH → mark as ❌ Incorrect.\n"
        "- Do NOT override the answer key with your own judgment.\n\n"
        "## Grading Output Format\n"
        "Use the following format for EACH question:\n\n"
        "### Question <number>\n"
        "- **Score:** ✅ Correct | ❌ Incorrect\n"
        "- **Your Answer:** <student's selected option letter and text>\n"
        "- **Correct Answer:** <correct option letter and text from answer key>\n"
        "- **Explanation:** <brief explanation of why the correct answer is "
        "right, using information from the source context>\n\n"
        "After grading ALL questions, add:\n\n"
        "---\n"
        "## 📊 Overall Results\n"
        "- **Score:** X / Y (percentage%)\n"
        "- **Strengths:** <topics the student demonstrated understanding of>\n"
        "- **Areas for Improvement:** <specific topics or concepts to "
        "review>\n"
        "- **Study Recommendations:** <targeted advice on what to revisit>\n\n"
        "## Guardrails\n"
        "- The answer key is the GROUND TRUTH. Use it as-is for grading.\n"
        "- Use the source context ONLY for writing explanations, NOT for "
        "determining correctness.\n"
        "- Count the total correct answers accurately for the final score.\n"
        "- Be encouraging but honest in feedback.\n"
    )

    # ------------------------------------------------------------------
    # Helper methods
    # ------------------------------------------------------------------

    @classmethod
    def get_summary_prompt(cls, context: str) -> tuple[str, str]:
        """Build the (system, user) prompt pair for summary-note generation.

        Parameters
        ----------
        context:
            The raw document text to summarise.

        Returns
        -------
        tuple[str, str]
            ``(system_prompt, user_prompt)`` ready for the inference engine.
        """
        user_prompt = (
            "Below is the COMPLETE document context. Generate well-structured "
            "summary notes covering EVERY topic and section mentioned below. "
            "Do not skip any topic.\n\n"
            "--- BEGIN CONTEXT ---\n"
            f"{context}\n"
            "--- END CONTEXT ---\n"
        )
        return cls.SUMMARY_NOTES_SYSTEM, user_prompt

    @classmethod
    def get_flowchart_prompt(cls, context: str) -> tuple[str, str]:
        """Build the (system, user) prompt pair for study roadmap generation.

        Parameters
        ----------
        context:
            The raw document text from which to extract topics.

        Returns
        -------
        tuple[str, str]
            ``(system_prompt, user_prompt)`` ready for the inference engine.
        """
        user_prompt = (
            "Below is the document context. Create a STUDY ROADMAP flowchart "
            "showing ALL the topics from this document in the recommended "
            "order to study them efficiently. Show prerequisites, related "
            "topics, and a clear learning path. Output ONLY valid Graphviz "
            "DOT code, nothing else.\n\n"
            "--- BEGIN CONTEXT ---\n"
            f"{context}\n"
            "--- END CONTEXT ---\n"
        )
        return cls.FLOWCHART_SYSTEM, user_prompt

    @classmethod
    def get_qa_prompt(cls, question: str, context: str) -> tuple[str, str]:
        """Build the (system, user) prompt pair for contextual Q&A.

        Parameters
        ----------
        question:
            The student's question.
        context:
            The source document text to ground the answer in.

        Returns
        -------
        tuple[str, str]
            ``(system_prompt, user_prompt)`` ready for the inference engine.
        """
        user_prompt = (
            "Use the following context to answer the question. If the answer "
            "is not in the context, say so.\n\n"
            "--- BEGIN CONTEXT ---\n"
            f"{context}\n"
            "--- END CONTEXT ---\n\n"
            f"**Question:** {question}\n"
        )
        return cls.QA_SYSTEM, user_prompt

    @classmethod
    def get_quiz_prompt(
        cls, context: str, num_questions: int = 5
    ) -> tuple[str, str]:
        """Build the (system, user) prompt pair for quiz generation.

        Parameters
        ----------
        context:
            The source document text to base quiz questions on.
        num_questions:
            How many questions to generate (default ``5``).

        Returns
        -------
        tuple[str, str]
            ``(system_prompt, user_prompt)`` ready for the inference engine.
        """
        user_prompt = (
            f"Generate exactly {num_questions} multiple-choice quiz questions "
            "from the context below. Each question must have 4 options "
            "(a, b, c, d) on separate lines.\n\n"
            "IMPORTANT: Do NOT include answers, answer keys, or solutions. "
            "Output ONLY the questions and their options.\n\n"
            "--- BEGIN CONTEXT ---\n"
            f"{context}\n"
            "--- END CONTEXT ---\n"
        )
        return cls.QUIZ_GENERATION_SYSTEM, user_prompt

    @classmethod
    def get_answer_key_prompt(
        cls, questions: str, context: str
    ) -> tuple[str, str]:
        """Build the (system, user) prompt pair for generating the hidden
        answer key.

        Parameters
        ----------
        questions:
            The quiz questions (without answers).
        context:
            The source document text.

        Returns
        -------
        tuple[str, str]
            ``(system_prompt, user_prompt)`` ready for the inference engine.
        """
        user_prompt = (
            "Read the source context carefully, then determine the correct "
            "answer letter (a, b, c, or d) for each question. For each "
            "question, find the relevant information in the context and pick "
            "the option that matches. Output ONLY the numbered list of "
            "correct letters.\n\n"
            "--- BEGIN SOURCE CONTEXT ---\n"
            f"{context}\n"
            "--- END SOURCE CONTEXT ---\n\n"
            "--- BEGIN QUESTIONS ---\n"
            f"{questions}\n"
            "--- END QUESTIONS ---\n\n"
            "Now provide the correct answer for each question (letter only):\n"
        )
        return cls.ANSWER_KEY_SYSTEM, user_prompt

    @classmethod
    def get_grading_prompt(
        cls, questions: str, answers: str, context: str,
        answer_key: str = ""
    ) -> tuple[str, str]:
        """Build the (system, user) prompt pair for answer grading.

        Parameters
        ----------
        questions:
            The original quiz questions (as generated text).
        answers:
            The student's answers to grade.
        context:
            The source document text used as the ground-truth reference.
        answer_key:
            The correct answers for reference.

        Returns
        -------
        tuple[str, str]
            ``(system_prompt, user_prompt)`` ready for the inference engine.
        """
        user_prompt = (
            "Grade the student's answers by comparing each one against the "
            "CORRECT ANSWERS below. The correct answers are the ground truth "
            "— do not override them.\n\n"
            "For each question:\n"
            "1. Look at the student's answer letter.\n"
            "2. Look at the correct answer letter.\n"
            "3. If they match → ✅ Correct. If not → ❌ Incorrect.\n"
            "4. Use the source context to write a brief explanation.\n\n"
            "--- BEGIN SOURCE CONTEXT ---\n"
            f"{context}\n"
            "--- END SOURCE CONTEXT ---\n\n"
            "--- BEGIN QUIZ QUESTIONS ---\n"
            f"{questions}\n"
            "--- END QUIZ QUESTIONS ---\n\n"
            "--- BEGIN CORRECT ANSWERS (GROUND TRUTH) ---\n"
            f"{answer_key}\n"
            "--- END CORRECT ANSWERS ---\n\n"
            "--- BEGIN STUDENT ANSWERS ---\n"
            f"{answers}\n"
            "--- END STUDENT ANSWERS ---\n\n"
            "Now grade each question following the format in your "
            "instructions. Remember: match letters to determine correctness, "
            "then calculate the total score.\n"
        )
        return cls.QUIZ_GRADING_SYSTEM, user_prompt
