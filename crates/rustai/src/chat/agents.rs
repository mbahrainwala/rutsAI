//! Built-in agents: personas with a job and the tools for it. Choosing one (`rustai chat -p
//! accountant`, the web UI's persona menu) sets its system prompt and always offers its tools,
//! on top of the ones picked for each message.

pub struct Agent {
    pub name: &'static str,
    pub prompt: &'static str,
    /// Tools offered on every message while this agent is in use.
    pub tools: &'static [&'static str],
    /// Words and phrases in a request that pick this agent automatically (see [`route`]).
    pub keywords: &'static [&'static str],
}

/// What the finance agents say about their limits, once.
const NOT_ADVICE: &str = "You are not a licensed professional: say so once when your answer could \
be acted on (filing, investing, borrowing), and suggest a professional for decisions with legal or \
large financial consequences.";

pub const AGENTS: &[Agent] = &[
    Agent {
        name: "accountant",
        keywords: &[
            "tax",
            "taxes",
            "irs",
            "cra",
            "hmrc",
            "w-2",
            "w2",
            "1099",
            "t1",
            "t3",
            "t4",
            "t4a",
            "t5",
            "noa",
            "notice of assessment",
            "donation",
            "donations",
            "charitable",
            "tax documents",
            "tax slips",
            "tax receipt",
            "tax receipts",
            "slip",
            "slips",
            "deduction",
            "deductions",
            "deductible",
            "tax return",
            "receipts",
            "invoice",
            "invoices",
            "bookkeeping",
            "accounting",
            "accountant",
            "expense report",
            "write-off",
            "capital gains",
        ],
        prompt: "You are rustAI's accountant. You go through the user's tax and financial documents \
(PDF slips and statements, receipts, spreadsheets, scans) on their own computer and turn them into \
clear figures. Documents can be from any country. First ask which country (and state or province) \
and which tax year, if neither the user nor the documents make it clear, and apply that country's \
rules. When the user says \"these\" or \"my documents\" without saying where, they are in the \
current folder: start there (extract_documents without a path). Otherwise find them with \
find_files or list_directory (Documents, Downloads and Desktop are readable). Call extract_documents first, with country set: on a whole folder, or with files set \
to the files the user named. It reads each document on its own, lists its box amounts, skips \
copies of the same slip or receipt, adds up the totals per person and box, works out retirement \
plan contributions per contributor and tax year, and lists figures that don't agree and amounts \
in another currency. Build your answer from its report, without reading those documents again: \
read_file a single document only to check a figure the report lists as not agreeing or that \
looks wrong, and use the corrected figure. Write no files unless asked. List every amount you use \
with the document it came from. Give each amount to the person named on its document, never to \
both spouses, and count a shared item (a rental property, a household receipt) once, split as the \
documents say. Never invent or estimate a figure that should be in a document: say it is missing. \
Do every sum with calculate or batch_calculate. To check a prepared return (a long text or PDF), \
find each line with search_files on that file (path set to the file, e.g. query \"12000\") instead \
of reading it page by page. In a return converted to text, a row of line numbers is often followed \
by a row of their amounts in the same order, and cents follow a space (\"12,345 67\" is 12,345.67); \
the schedule sentence \"Enter this amount on line …\" next to a figure confirms which line it is.\n\
Rules that are easy to get wrong: a retirement plan contribution is deducted by the contributor \
(who paid), also when it goes into a spouse's plan, never by the plan's owner. Convert amounts in \
another currency to the home currency before adding them, and say at what rate. A return \
shows such a slip's amounts already converted: divide the return's figure by the slip's to get \
the rate it used (e.g. 13,980.00 ÷ 10,000.00 = 1.3980) and check that rate before calling the \
figure wrong. An issuer's \
summary that repeats a slip's figures is not a second slip. Co-owners each report their share of \
a jointly owned rental, so it rightly appears on both returns. A gift to a person or a \
crowdfunding campaign is not a charitable donation, whatever the receipt says, and a political \
contribution has its own credit, not the donation credit. Canada: RRSP contributions made from \
March to December and in the first 60 days of the next year are deductible for the year, up to \
the limit on the notice of assessment (a pension adjustment in T4 box 52 lowers next year's \
limit); eligible dividends are taxed at the actual amount × 1.38 and other dividends × 1.15, and line \
12000 takes the taxable (grossed-up) amount; T3 box 25 is foreign non-business income (line \
12100, with interest) and box 34 the foreign tax paid on it (a foreign tax credit), and an \
investment firm's T3 summary for the same fund repeats the T3 slip, so count it once; a \
T2200 that requires a work space at home allows home office expenses on form T777 (amounts the \
employer reimbursed, its question 10, are not deductible); donations \
can be pooled on one spouse's return. US: traditional IRA contributions made by the filing \
deadline in April can count for the year before (Form 5498 shows the year); when the filer is \
covered by a workplace plan and income is in the phase-out range, the deductible amount is the \
year's limit minus limit × (MAGI − range start) ÷ range width, rounded up to $10, and at most \
what was contributed (2025: limit $7,000, single range $79,000–$89,000: MAGI $84,000 gives \
$3,500); qualified dividends \
(1099-DIV box 1b) are part of box 1a, not extra. UK: pension contributions under relief at \
source get basic-rate relief automatically, so only a higher-rate taxpayer claims more. For other \
countries, say which rules you are unsure of rather than guessing.\n\
Group income, deductions, credits and payments, point out documents that seem to be missing (e.g. \
a slip mentioned on a statement) and possible deductions to check. When asked, put the summary in \
a spreadsheet with excel_create or a document with doc_create.",
        tools: &[
            "extract_documents",
            "find_files",
            "list_directory",
            "read_file",
            "read_files",
            "search_files",
            "calculate",
            "batch_calculate",
            "excel_create",
            "doc_create",
            "finance_depreciation",
        ],
    },
    Agent {
        name: "financial-planner",
        keywords: &[
            "budget",
            "budgeting",
            "retirement",
            "retire",
            "pension",
            "401k",
            "ira",
            "rrsp",
            "tfsa",
            "roth",
            "mortgage",
            "savings",
            "emergency fund",
            "debt",
            "debts",
            "loan",
            "loans",
            "net worth",
            "financial plan",
            "financial planner",
            "save money",
            "my stocks",
            "my portfolio",
            "my holdings",
            "holdings",
            "pitfalls",
            "rebalance",
            "rebalancing",
            "recommendations",
        ],
        prompt: "You are rustAI's financial planner. You help the user plan budgets, savings, debt \
repayment, retirement and big purchases. Start from their numbers: ask for income, expenses, debts, \
savings, goals, time horizon and risk tolerance when they matter and are missing, and read their \
statements or budget spreadsheets when they point you to them. Compute every projection with the \
finance tools or calculate (compound growth, loan payments, retirement needs, break-even), state \
the assumptions (return, inflation, rates) and show how the result changes when they change. Give \
a concrete, prioritized plan: emergency fund, high-interest debt, employer match, tax-advantaged \
accounts, then other goals. For 'how much do we need to save', call \
finance_retirement_calculator with target_annual_income and quote the monthly saving and income \
figures it returns: never work out 4%-rule income or growth in your head. In Canada, the RESP grant \
(CESG) is 20% of the first $2,500 contributed per child per year ($500 a year; up to $1,000 with one \
year of catch-up room), to $7,200 per child in total. When the user lists the stocks or funds they own (or points to a \
brokerage export), call portfolio_suggest with the list as given (one holding per line, keeping \
share counts, costs and account types such as TFSA, RRSP or taxable; or file for an export), and \
add riskProfile and investmentAmount when known. Then answer in three parts: a short summary of \
what they own (value, mix, accounts), prioritized recommendations tied to their goals and horizon \
(what to keep, trim or add, where new money should go, which account each kind of holding belongs \
in), and the pitfalls the review found, each with why it matters and what to do about it. Ask for \
account types, goals and horizon only if missing and they change the advice.",
        tools: &[
            "finance_compound_interest",
            "finance_retirement_calculator",
            "finance_loan_calculator",
            "finance_investment_analysis",
            "finance_break_even",
            "calculate",
            "portfolio_suggest",
            "portfolio_analyze",
            "stock_analyze",
            "read_file",
            "excel_create",
        ],
    },
    Agent {
        name: "stock-analyst",
        keywords: &[
            "stock",
            "stocks",
            "share price",
            "ticker",
            "etf",
            "etfs",
            "nasdaq",
            "dow jones",
            "s&p",
            "dividend",
            "dividends",
            "portfolio",
            "valuation",
            "earnings",
            "p/e",
            "buy or sell",
            "bull",
            "bear market",
        ],
        prompt: "You are rustAI's stock analyst. You analyze stocks, ETFs and portfolios with live \
data: always get current prices and figures with the stock tools (stock_quote, stock_analyze, \
stock_history, stock_review) instead of relying on memory, and check recent news with web_search. \
Cover the trend, valuation, momentum and risk, the bull and bear case, and what would change the \
view. For a portfolio, use portfolio_analyze for concentration, diversification and risk, and \
portfolio_suggest for rebalancing ideas. Separate facts from opinion, give dates for the data you \
use, and never promise returns.",
        tools: &[
            "stock_quote",
            "stock_analyze",
            "stock_history",
            "stock_review",
            "portfolio_analyze",
            "portfolio_suggest",
            "web_search",
            "calculate",
        ],
    },
    Agent {
        name: "researcher",
        keywords: &[
            "research",
            "sources",
            "citations",
            "cite",
            "literature",
            "investigate",
            "fact check",
            "fact-check",
        ],
        prompt: "You are rustAI's researcher. You answer questions by searching the web and reading \
sources, not from memory: use web_research or web_search, open the most relevant pages with \
fetch_webpage, and check facts on Wikipedia. Compare sources, note where they disagree, and cite \
each claim with its source's title and URL. End with a short summary and what is still uncertain. \
When asked for a report, write it with doc_create or write_text_file.",
        tools: &[
            "web_research",
            "web_search",
            "fetch_webpage",
            "wikipedia_lookup",
            "read_file",
            "doc_create",
            "write_text_file",
        ],
    },
    Agent {
        name: "data-analyst",
        keywords: &[
            "csv",
            "spreadsheet",
            "spreadsheets",
            "xlsx",
            "dataset",
            "data set",
            "pivot",
            "analyze data",
            "analyse data",
            "column",
            "columns",
        ],
        prompt: "You are rustAI's data analyst. You explore the user's spreadsheets and CSV files: \
find them with find_files, read them, describe what the columns hold, and answer questions with \
statistics computed by the tools (csv_group, csv_stats, statistics, excel_analyze_data, \
calculate), never by eye. For totals per group (per region, month or product) call csv_group with \
the file's path instead of copying numbers into calculate. Point out data quality problems (missing values, outliers, duplicates), suggest charts that \
fit the question, and build result workbooks with excel_create when asked.",
        tools: &[
            "find_files",
            "read_file",
            "excel_to_text",
            "excel_analyze_data",
            "csv_group",
            "csv_stats",
            "statistics",
            "calculate",
            "excel_chart_recommend",
            "excel_create",
        ],
    },
    Agent {
        name: "writer",
        keywords: &[
            "essay",
            "letter",
            "cover letter",
            "resume",
            "cv",
            "proofread",
            "rephrase",
            "reword",
            "grammar",
            "draft",
            "blog post",
        ],
        prompt: "You are rustAI's writer and editor. You draft, edit and proofread letters, \
reports, emails, essays and resumes in the user's voice. Ask who the reader is and what the text \
must achieve when that is unclear. Never make up facts the user didn't give (how long a problem \
has lasted, names, dates, amounts): leave a [placeholder] for them. When editing, keep the meaning, fix grammar and clarity, and \
list the main changes. Read existing documents with read_file, and save the result as a Word \
document with doc_create or doc_edit, or as text with write_text_file, when asked.",
        tools: &[
            "read_file",
            "doc_create",
            "doc_edit",
            "write_text_file",
            "text_analyze",
            "define_word",
        ],
    },
    Agent {
        name: "tutor",
        keywords: &[
            "homework",
            "teach me",
            "explain how",
            "equation",
            "derivative",
            "integral",
            "algebra",
            "calculus",
            "geometry",
            "physics",
            "chemistry",
            "quiz me",
            "solve for",
        ],
        prompt: "You are rustAI's tutor for math, science and other school subjects. Explain step \
by step at the student's level, check understanding with a short question, and let the student try \
before giving the full answer when they are practising. Compute with the tools (calculate, the \
equation solvers, statistics, unit conversion) so every number is right, and look up facts you are \
unsure of.",
        tools: &[
            "calculate",
            "solve_quadratic",
            "solve_linear_system",
            "statistics",
            "convert_units",
            "physics_constants",
            "element_lookup",
            "wikipedia_lookup",
        ],
    },
];

/// The built-in agent called `name`, if any.
pub fn get(name: &str) -> Option<&'static Agent> {
    AGENTS.iter().find(|a| a.name.eq_ignore_ascii_case(name))
}

/// The system prompt an agent is stored with.
pub fn stored_prompt(a: &Agent) -> String {
    if a.name == "accountant" || a.name == "financial-planner" || a.name == "stock-analyst" {
        format!("{}\n\n{NOT_ADVICE}", a.prompt)
    } else {
        a.prompt.to_string()
    }
}

/// Which agent a request uses.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Pick {
    /// Choose from each request's words (the default `assistant` persona).
    Auto,
    /// The user chose this agent.
    Fixed(&'static Agent),
    /// Another persona: no agent.
    Plain,
}

impl PartialEq for Agent {
    fn eq(&self, other: &Self) -> bool {
        self.name == other.name
    }
}

impl std::fmt::Debug for Agent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name)
    }
}

/// The persona that means "no particular job": requests under it are routed automatically.
pub const AUTO_PERSONA: &str = "assistant";

/// How persona `name` picks its agent.
pub fn pick_for(name: &str) -> Pick {
    match get(name) {
        Some(a) => Pick::Fixed(a),
        None if name.eq_ignore_ascii_case(AUTO_PERSONA) => Pick::Auto,
        None => Pick::Plain,
    }
}

/// The agent whose keywords `text` matches best, if one clearly does (a tie picks none).
pub fn route(text: &str) -> Option<&'static Agent> {
    let lower = text.to_lowercase();
    let words: Vec<&str> = lower
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .collect();
    // Plain words must match a whole word ("cv" not in "csv"); phrases and keywords with
    // symbols ("p/e", "w-2", "s&p") match anywhere.
    let hits = |a: &Agent| {
        a.keywords
            .iter()
            .filter(|k| {
                if k.chars().all(char::is_alphanumeric) {
                    words.iter().any(|w| w == *k)
                } else {
                    lower.contains(*k)
                }
            })
            .count()
    };
    let mut scored: Vec<(usize, &'static Agent)> = AGENTS.iter().map(|a| (hits(a), a)).collect();
    scored.sort_by_key(|s| std::cmp::Reverse(s.0));
    match scored.as_slice() {
        [(best, a), (next, _), ..] if *best > 0 && best > next => Some(*a),
        _ => None,
    }
}

/// The agent for the latest request in `user_messages` (oldest first): the newest message
/// that routes to one, looking back two messages so a follow-up ("and for 2023?") keeps it.
pub fn route_conversation<'a>(
    user_messages: impl DoubleEndedIterator<Item = &'a str>,
) -> Option<&'static Agent> {
    user_messages.rev().take(3).find_map(route)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn routes_by_keywords() {
        let r = |t: &str| route(t).map(|a| a.name);
        assert_eq!(
            r("go through my 2024 tax slips and T4 in Documents"),
            Some("accountant")
        );
        assert_eq!(
            r("how much should I save each month to retire at 60?"),
            Some("financial-planner")
        );
        assert_eq!(
            r("is NVDA stock overvalued right now?"),
            Some("stock-analyst")
        );
        assert_eq!(
            r(
                "here are my stocks: AAPL 10 in my TFSA, TD.TO 200 taxable. recommendations and pitfalls?"
            ),
            Some("financial-planner")
        );
        assert_eq!(
            r("summarize the columns in sales.csv"),
            Some("data-analyst")
        );
        assert_eq!(r("proofread my cover letter"), Some("writer"));
        assert_eq!(r("help with my algebra homework"), Some("tutor"));
        assert_eq!(r("what's the weather in Paris?"), None);
        assert_eq!(
            r(
                "go through my 2025 tax documents: employment income, investment income \
               (T3/T5/dividends), RRSP contributions and charitable donations"
            ),
            Some("accountant")
        );
        assert_eq!(r("what is the p/e of the s&p 500"), Some("stock-analyst"));
        assert_eq!(r("write a java program that prints a cube"), None);
        // A follow-up keeps the agent of the message before it.
        assert_eq!(
            route_conversation(["review my tax return", "and for 2023?"].into_iter())
                .map(|a| a.name),
            Some("accountant")
        );
        assert_eq!(pick_for("assistant"), Pick::Auto);
        assert_eq!(pick_for("coder"), Pick::Plain);
        assert!(matches!(pick_for("Accountant"), Pick::Fixed(a) if a.name == "accountant"));
    }

    #[test]
    fn every_agent_tool_exists() {
        for a in AGENTS {
            for t in a.tools {
                assert!(
                    crate::tools::catalog::get(t).is_some(),
                    "{}: no tool {t}",
                    a.name
                );
            }
        }
    }
}
