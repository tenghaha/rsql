"""Prompt templates, transcribed from the paper's appendix A.3.

Every template here is a faithful transcription of *Reasoning-SQL* (arXiv:2503.23157v2),
appendix A.3, with placeholders written as ``{NAME}``. Templates that this reproduction
adds (schema linking, self-correction) are marked ``[ours]`` in their docstring so they
can never be mistaken for the paper's own prompts.

Rendering goes through :func:`render`, which only substitutes *known* placeholders -- SQL
bodies full of ``{`` or ``%`` can therefore be inserted safely.
"""

from __future__ import annotations

import re

__all__ = [
    "ADMIN_INSTRUCTIONS",
    "GRPO_PROMPT",
    "SFT_PROMPT",
    "NO_REASONING_PROMPT",
    "JUDGE_PROMPT",
    "STAR_PROMPT",
    "SCHEMA_LINK_PROMPT",
    "CORRECTION_PROMPT",
    "ICL_REASONING_SQL",
    "ICL_QUERY_PLAN",
    "ICL_DIVIDE_AND_CONQUER",
    "ICL_ACT_SQL",
    "PROMPT_VERSION",
    "render",
    "grpo_prompt",
    "sft_prompt",
]

#: bump whenever any template below changes (schema-link cache keys include it)
PROMPT_VERSION = "v1"

_PLACEHOLDER = re.compile(r"\{([A-Z_]+)\}")


def render(template: str, **kwargs: str) -> str:
    """Substitute ``{NAME}`` placeholders; unknown placeholders are left untouched."""

    def _sub(match: re.Match) -> str:
        key = match.group(1)
        return str(kwargs[key]) if key in kwargs else match.group(0)

    return _PLACEHOLDER.sub(_sub, template)


# ---------------------------------------------------------------------------
# Database admin instructions (appendix A.3, page 19) -- shared by the prompts
# ---------------------------------------------------------------------------
ADMIN_INSTRUCTIONS = """1. SELECT Clause:
   - Only select columns mentioned in the user's question.
   - Avoid unnecessary columns or values.
2. Aggregation (MAX/MIN):
   - Always perform JOINs before using MAX() or MIN().
3. ORDER BY with Distinct Values:
   - Use GROUP BY <column> before ORDER BY <column> ASC|DESC to ensure distinct values.
4. Handling NULLs:
   - If a column may contain NULL values (indicated by "None" or explicitly mentioned), include a JOIN or WHERE <column> IS NOT NULL.
5. FROM/JOIN Clauses:
   - Include only essential tables for answering the question.
6. Strictly Follow Hints:
   - Adhere to all provided hints.
7. Thorough Question Analysis:
   - Address all conditions mentioned in the question.
8. DISTINCT Keyword:
   - Use SELECT DISTINCT when unique values (e.g., IDs, URLs) are needed.
9. Column Selection:
   - Analyze column descriptions and hints carefully to choose correctly when similar columns exist.
10. String Concatenation:
   - Never use || ' ' || or other concatenation in SELECT.
11. JOIN Preference:
   - Prioritize INNER JOIN over nested SELECT statements.
12. Date Processing:
   - Use STRFTIME() for date manipulations (e.g., STRFTIME('%Y', SOMETIME))."""


# ---------------------------------------------------------------------------
# SQL Reasoning Prompt -- used for GRPO (appendix A.3, page 21)
# ---------------------------------------------------------------------------
GRPO_PROMPT = """Instructions: You are an experienced database expert. Now you need to generate a SQL query given the database information, a question and some additional information. The database structure is defined by the following table schemas (comments after '-' provide additional column descriptions).
Note that the "Example Values" are actual values from the column. Some columns might contain the values that are directly related to the question. Use this information to justify which columns to use.
Given the table schema information description and the Question, you will be given table creation statements and you need to understand the database and columns to generate a single SQLite query that can answer the user's question.
Database admin instructions:
{ADMIN_INSTRUCTIONS}
[Table creation statements]
{DATABASE_SCHEMA}
Now is the real question, following the instruction and examples, generate the SQL query.
Question:
{QUESTION} Hint: {HINT}
Respond in the following format:
<reasoning>
Your detailed and step-by-step thinking path toward finding the correct SQL query
</reasoning>
<answer>
```sql
Your predicted SQL query
```
</answer>
Now is your turn to respond in the above format."""


# ---------------------------------------------------------------------------
# SQL Generation Supervised Fine-tuning Prompt (appendix A.3, page 21)
# ---------------------------------------------------------------------------
SFT_PROMPT = """Instructions: You are an experienced database expert. Now you need to generate a SQL query given the database information, a question and some additional information. The database structure is defined by the following table schemas (comments after '-' provide additional column descriptions).
Note that the "Example Values" are actual values from the column. Some columns might contain values directly related to the question. Use this information to justify which columns to use.
Given the table schema information description and the Question, you will be provided table creation statements. You need to understand the database and columns to generate a single SQLite query that answers the user's question.
Database admin instructions:
{ADMIN_INSTRUCTIONS}
[Table creation statements]
{DATABASE_SCHEMA}
[Question]
{QUESTION} {HINT}
Respond strictly in the following format:
```sql
Your predicted SQL query
```"""


#: Ablation variant from Table 1 ("no reasoning"): same prompt, answer-only reply format.
NO_REASONING_PROMPT = """Instructions: You are an experienced database expert. Now you need to generate a SQL query given the database information, a question and some additional information. The database structure is defined by the following table schemas (comments after '-' provide additional column descriptions).
Note that the "Example Values" are actual values from the column. Some columns might contain the values that are directly related to the question. Use this information to justify which columns to use.
Given the table schema information description and the Question, you will be given table creation statements and you need to understand the database and columns to generate a single SQLite query that can answer the user's question.
Database admin instructions:
{ADMIN_INSTRUCTIONS}
[Table creation statements]
{DATABASE_SCHEMA}
Now is the real question, following the instruction and examples, generate the SQL query.
Question:
{QUESTION} Hint: {HINT}
Respond strictly in the following format:
```sql
Your predicted SQL query
```
Now is your turn to respond in the above format."""


# ---------------------------------------------------------------------------
# SQL Generation Divide-and-Conquer Prompt -- used for STaR-SFT (page 20)
# ---------------------------------------------------------------------------
STAR_PROMPT = """You are an experienced database expert. Now you need to generate a SQLite query given the database information, a question and some additional information. The database structure is defined by table schemas (some columns provide additional column descriptions in the options).
Given the table schema information description and the Question, you will be given table creation statements and you need to understand the database and columns.
You will be using a method called "recursive divide-and-conquer approach to SQL query generation from natural language."
Here is a high-level description of the steps:
1. Divide (Decompose Sub-question with Pseudo SQL): The complex natural language question is recursively broken down into simpler sub-questions. Each sub-question targets a specific piece of information or logic required for the final SQL query.
2. Conquer (Real SQL for sub-questions): For each sub-question (and the main question initially), a "pseudo-SQL" fragment is formulated. This pseudo-SQL represents the intended SQL logic but might have placeholders for answers to the decomposed sub-questions.
3. Combine (Reassemble): Once all sub-questions are resolved and their corresponding SQL fragments are generated, the process reverses. The SQL fragments are recursively combined by replacing the placeholders in the pseudo-SQL with the actual generated SQL from the lower levels.
4. Final Output: This bottom-up assembly culminates in the complete and correct SQL query that answers the original complex question.
Database admin instructions:
{ADMIN_INSTRUCTIONS}
Now is the real question, following the instruction and examples, generate the SQLite Query with Recursive Divide-and-Conquer approach. Follow all steps from the strategy. When you get to the final query, output the query string ONLY in the format ```sql ... ```.
Make sure you only output one single query.
Table creation statements
{DATABASE_SCHEMA}
Question
{QUESTION} {HINT}
Answer
Repeating the question and generating the SQL with Recursive Divide-and-Conquer."""


# ---------------------------------------------------------------------------
# LLM-as-a-judge prompt (appendix A.3, page 18)
# ---------------------------------------------------------------------------
JUDGE_PROMPT = """You are an experienced database expert. Your task is to evaluate a generated SQL query by comparing it to the ground truth (gold) query and then assign a score between 0.0 and 2.0. A higher score indicates the predicted query is more correct, while a score of 0.0 means it is completely incorrect.
Follow these evaluation rules strictly:
1. SELECT Clause:
   - Only select columns that are mentioned in the user's question.
   - Do not include unnecessary columns or values.
2. Aggregation (MAX/MIN):
   - Always perform JOINs before applying MAX() or MIN().
3. ORDER BY with Distinct Values:
   - Use a GROUP BY <column> before an ORDER BY <column> ASC|DESC to ensure distinct values.
4. Handling NULLs:
   - If a column may contain NULL values (indicated by "None" in value examples or explicitly mentioned), include a JOIN or a WHERE <column> IS NOT NULL clause.
5. FROM/JOIN Clauses:
   - Only include the tables essential for answering the question.
6. Strictly Follow Hints:
   - Adhere to all hints provided with the question.
7. Thorough Question Analysis:
   - Ensure all conditions and requirements mentioned in the question are addressed.
8. DISTINCT Keyword:
   - Use SELECT DISTINCT when the question requires unique values (e.g., IDs, URLs) or when column statistics (Value Statics) indicate its necessity.
9. Column Selection:
   - Carefully analyze column descriptions and hints to choose the correct column when similar columns exist across tables.
10. String Concatenation:
   - Do not use any string concatenation methods (e.g., || ' ' ||) in the SELECT clause.
11. JOIN Preference:
   - Prefer using INNER JOIN over nested SELECT statements.
12. Date Processing:
   - Use STRFTIME() for any date manipulations (e.g., STRFTIME('%Y', SOMETIME) to extract the year).
You are provided with the following inputs:
- Question: {QUESTION}
- Hint: {HINT}
- Gold Query: {GOLD_QUERY}
- Predicted Query: {PREDICTED_QUERY}
Based on the above, return a single numeric score between 0.0 and 2.0 that reflects how correct the predicted query is compared to the gold query. Respond with only the score and no additional explanation."""


# ---------------------------------------------------------------------------
# [ours] Schema linking -- the paper outsources this to Gemini-1.5-Pro (CHESS); our
# replacement must be swappable, so it gets its own prompt and always falls back.
# ---------------------------------------------------------------------------
SCHEMA_LINK_PROMPT = """You are an experienced database expert. Given a question and a database schema, select ONLY the tables and columns that are needed to answer the question.
Rules:
- Prefer the smallest set of tables that can answer the question.
- Always include the primary-key and foreign-key columns needed to join the selected tables.
- Use the "Example Values" comments to resolve entity mentions in the question to the right column.
- If a column's description or example values match a literal in the question, include that column.
Return a single JSON object and nothing else, in this exact shape:
{"tables": ["table_a", "table_b"], "columns": ["table_a.col1", "table_b.col2"]}

[Database schema]
{DATABASE_SCHEMA}

[Question]
{QUESTION}

[Hint]
{HINT}

JSON:"""


#: [ours] One round of execution-feedback self-correction (CHASE-SQL style). The paper's
#: pipeline uses CHASE-SQL's self-correction; this is a minimal stand-in.
CORRECTION_PROMPT = """Instructions: You are an experienced database expert. The SQLite query below failed to execute against the database. Fix it.
Database admin instructions:
{ADMIN_INSTRUCTIONS}
[Table creation statements]
{DATABASE_SCHEMA}
[Question]
{QUESTION} Hint: {HINT}
[Previous query]
{PREVIOUS_SQL}
[Execution error]
{ERROR}
Respond in the following format:
<reasoning>
Your reasoning about the error and the fix
</reasoning>
<answer>
```sql
The corrected SQLite query
```
</answer>"""


# ---------------------------------------------------------------------------
# In-context learning examples (appendix A.2/A.3, pages 22-25)
# ---------------------------------------------------------------------------
_ICL_SCHEMA = """CREATE TABLE Product
(
ProductID INTEGER primary key autoincrement,
StandardCost REAL not null, -- Example Values: `(0.0,)`
Name TEXT not null unique, -- Example Values: `('AWC Logo Cap',)`
);
CREATE TABLE ProductCostHistory
(
foreign key (ProductID) references Product(ProductID),
StandardCost REAL not null, -- Example Values: `(12.0278,)`
ProductID INTEGER not null, -- Example Values: `(707,)`
StartDate DATE not null, --
primary key (ProductID, StartDate),
);"""

_ICL_QUESTION = """List the products whereby the standard cost is $80 more than previous standard cost in history."""

_ICL_HINT = """SUBTRACT(Product.StandardCost, CostHistory.StandardCost)>80"""

_ICL_SQL = """SELECT DISTINCT P.Name FROM Product P INNER JOIN ProductCostHistory CH ON P.ProductID = CH.ProductID WHERE P.StandardCost - CH.StandardCost > 80;"""

ICL_REASONING_SQL = f"""Table creation statements:
{_ICL_SCHEMA}
Question:
{_ICL_QUESTION} Hint: {_ICL_HINT}
Reasoning:
To answer the question, we need to find products where the current standard cost is $80 more than their previous standard cost in history. Here's a step-by-step breakdown of how to derive the SQL query:
1. Identify Relevant Tables and Columns:
- We need data from the Product table to get the product names and their current standard costs.
- We need data from the ProductCostHistory table to get the historical standard costs.
2. Determine the Join Condition:
- Join the Product table with ProductCostHistory on the ProductID column.
3. Filter Based on the Condition:
- Include only those products where the current standard cost is $80 more than the previous standard cost.
4. Select the Required Columns:
- Select the Name column from Product.
5. Ensure Distinct Values:
- Ensure distinct values through the join condition.
Answer:
```sql
{_ICL_SQL}
```"""

ICL_QUERY_PLAN = f"""Table creation statements:
{_ICL_SCHEMA}
Question:
{_ICL_QUESTION}
Hint:
{_ICL_HINT}
Query Plan Guided SQL Generation:
Step-by-Step Reasoning:
1. Initialization:
- Open tables: Product, ProductCostHistory.
2. Columns Needed:
- Product: StandardCost (current), Name.
- ProductCostHistory: StandardCost (historical), ProductID.
3. Table JOIN Operation:
- INNER JOIN on Product.ProductID = ProductCostHistory.ProductID.
4. Filter Condition:
- Select products where current StandardCost exceeds historical StandardCost by more than $80: Product.StandardCost - ProductCostHistory.StandardCost > 80
5. Select Final Column:
- DISTINCT product names (Product.Name).
Final Optimized SQL Query:
```sql
{_ICL_SQL}
```"""

ICL_DIVIDE_AND_CONQUER = f"""Table creation statements:
{_ICL_SCHEMA}
Question:
{_ICL_QUESTION}
Hint:
{_ICL_HINT}
Divide and Conquer:
1. Main Question Analysis:
- Identify products whose current standard cost is at least $80 greater than historical costs.
- Join tables Product and ProductCostHistory on ProductID.
- Pseudo SQL: SELECT DISTINCT Product.Name FROM Product INNER JOIN ProductCostHistory ON Product.ProductID = ProductCostHistory.ProductID WHERE <condition>;
2. Sub-question (StandardCost difference):
- Condition: Product.StandardCost - ProductCostHistory.StandardCost > 80
Assemble SQL:
- SQL condition: Product.StandardCost - ProductCostHistory.StandardCost > 80
- Complete SQL query:
Simplification and Optimization:
- Query is straightforward and optimized.
Final SQL Query:
```sql
{_ICL_SQL}
```"""

ICL_ACT_SQL = f"""Table creation statements:
{_ICL_SCHEMA}
Question:
{_ICL_QUESTION}
Hint:
{_ICL_HINT}
Query Plan Guided SQL Generation:
Reasoning:
- According to "list the products", columns [Product.Name] may be used.
- According to "standard cost is $80 more than previous standard cost", columns [Product.StandardCost, ProductCostHistory.StandardCost] may be used.
- Tables [Product, ProductCostHistory] will be joined using [ProductID].
- Condition [(Product.StandardCost - ProductCostHistory.StandardCost) > 80] must be applied.
Final Answer:
```sql
{_ICL_SQL}
```"""


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _prompt_builder(template: str):
    def build(database_schema: str, question: str, hint: str = "") -> str:
        return render(
            template,
            ADMIN_INSTRUCTIONS=ADMIN_INSTRUCTIONS,
            DATABASE_SCHEMA=database_schema,
            QUESTION=question,
            HINT=hint or "",
        )

    return build


grpo_prompt = _prompt_builder(GRPO_PROMPT)
sft_prompt = _prompt_builder(SFT_PROMPT)
