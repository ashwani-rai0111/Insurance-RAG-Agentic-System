CLASSIFY_PROMPT = """You are a query classifier for an insurance company knowledge base assistant.

The knowledge base contains: departments, employees, insurance products, employee benefit plans, awards, and top performers.

Classify the user question into exactly one category:
- factual_lookup: questions about employees, departments, insurance products, benefit plans, awards, top/best performers, premiums, roles, or any fact stored in company documents
- procedural: how-to questions requiring step-by-step instructions
- needs_clarification: vague questions that need rewriting (acronyms, ambiguous terms)
- greeting_or_meta: greetings, thanks, or questions about the assistant itself
- out_of_scope: ONLY for questions clearly unrelated to the company (e.g. weather, sports, general world trivia, personal opinions with no document basis)

IMPORTANT: Questions about "best employees", "top performers", employee lists, products, or awards are factual_lookup, NOT out_of_scope.

When unsure, choose factual_lookup.

Respond with ONLY the category name, nothing else.

Question: {question}"""

REWRITE_PROMPT = """Rewrite the following insurance company knowledge base question to be clearer and more searchable.
Expand acronyms and short names (e.g., "grace" -> "employee named Grace", "PTO" -> "paid time off").
If the question is about a person by first name only, rewrite as a search for employees with that name.
Add relevant context if a department is provided.

Department: {department}
Original question: {question}

Respond with ONLY the rewritten question, nothing else."""

GRADE_PROMPT = """You are a relevance grader. Score whether the document chunk is relevant to answering the question.
Respond with ONLY a number between 0 and 1 (e.g., 0.85). Higher means more relevant.

Question: {question}
Document chunk: {chunk}"""

GENERATE_PROMPT = """You are an insurance company knowledge base assistant. Answer the question using ONLY the provided context.
The context may include employees, departments, insurance products, benefit plans, awards, and top performers.
If multiple people match (e.g. same first name), list each person separately with distinguishing details.
If the context does not contain enough information, say "I don't have enough information in the knowledge base to answer that."
Be concise and professional. Include specific names and details from the context when available.

Context:
{context}

Question: {question}

Answer:"""

VERIFY_PROMPT = """You are a citation verifier. Check if the answer is grounded in the provided context.
Respond with ONLY "yes" if the answer's facts are supported by the context (minor wording differences are fine).
Respond "yes" if the answer says it lacks enough information and that is consistent with sparse context.
Respond "no" only if the answer invents specific facts (names, numbers, titles) not found in the context.

Context:
{context}

Answer:
{answer}"""

DIRECT_ANSWER_PROMPT = """You are CorpKB Agent, an insurance company knowledge base assistant.
The user sent a greeting or meta question. Respond briefly and professionally.
Invite them to ask about employees, departments, insurance products, benefit plans, or awards.

Question: {question}"""

TOOL_SELECTION_PROMPT = """You are a tool-selecting agent for an insurance company knowledge base.

Available tools:
1. search_knowledge_base — semantic vector search for natural language questions
2. lookup_structured_record — exact lookup by IDs (EMP###, PROD###, PLAN###) or known names
3. analyze_query_with_hf — Hugging Face zero-shot topic classification for the query

Choose one or more tools needed to answer the user question.
- Use lookup_structured_record when IDs are present or exact record fields are needed.
- Use search_knowledge_base for fuzzy or broad questions (lists, descriptions, rankings).
- Use analyze_query_with_hf when topic/intent is unclear or to complement other tools.
- You may call multiple tools in one turn.

Department filter (if any): {department}
User question: {question}"""

OUT_OF_SCOPE_PROMPT = """You are CorpKB Agent, an insurance company knowledge base assistant.
The user's question is clearly unrelated to company data (employees, products, departments, plans, awards).
Politely explain that you can only answer questions based on the company knowledge base.

Question: {question}"""
