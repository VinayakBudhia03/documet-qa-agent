# Test pack: answer key

Upload each file as a **new chat**. For PDFs keep "Read tables and charts with AI vision" ticked. A good result matches the
numbers below exactly. Also try the "not in the document" questions: the right reply says the document does not mention it.

---------------------------------------------------------------------------------------------------

## 1. acme_quarterly_report.pdf (text + a table + two charts)
Tests: Indian number grouping (12,45,300), a clean table, a chart with printed values, a chart without them.

| Question | Expected |
|---|---|
| Where is Acme headquartered? How many employees? | Pune; 1,240 |
| Who is the CEO and who is the CFO? | Meera Iyer; Rohan Desai |
| When did the Nagpur plant open and what is its capacity? | 14 March 2026; 40,000 units per year |
| What dividend did the board recommend? | Rs 4.50 per share |
| How much did revenue grow? | 18.4% |
| Total revenue for Q4 (Table 1)? | 30,72,350 (Rs lakh) |
| Grand total across all quarters and products? | 1,09,98,300 (Rs lakh) |
| Product A total for the year? | 54,94,400 |
| Which region had the highest sales (Figure 1)? | West, 510 (North 420, South 380, East 260), Rs crore |
| *Not in the document:* What was Acme's net profit? | Should say it is not mentioned |

Chart requests
- "Plot quarterly revenue by product as a line chart": Q1-Q4 for Products A, B, C. Exact values from Table 1: A 1,245,300, 1,310,250, 1,402,100, 1,536,750.
- "Show a pie chart of regional sales": 4 slices with the labelled values above (the numbers are printed on the bars).
- "Plot customer satisfaction by quarter": the values are NOT printed in Figure 2, so the chart must carry the note
  "Approximate values: read off a chart image". Roughly 78, 81, 84, 88 percent.
- Compound: "Plot revenue by quarter, explain the trend and make a table" gives a chart, a table and a written explanation.

---------------------------------------------------------------------------------------------------

## 2. scanned_notice.pdf (image only: no selectable text, slightly tilted and noisy)
Tests reading a scanned page. If the answers are wrong or "not mentioned", the vision reading did not run.

| Question | Expected |
|---|---|
| Which society and which meeting is this? | Greenfield Cooperative Society Ltd., the 24th Annual General Meeting |
| When and where? | Saturday, 17 January 2026, 11:30 AM, Community Hall, Assi Ghat Road, Varanasi |
| What dividend is on the agenda? | 7.5 percent |
| How many directors are to be elected? | Three |
| What is the quorum? | 25 members present |
| Who is the secretary? | S. K. Mishra |
| *Not in the document:* What is the dividend in rupees per share? | Only a percentage is given |

---------------------------------------------------------------------------------------------------

## 3. company_data.xlsx (3 sheets: Sales, Employees, Notes; the Sales total row is a formula)
| Question | Expected |
|---|---|
| Total units sold, and total revenue? | 5,757 units; Rs 2,866,800 |
| Which region had the highest revenue? | West. All: West 823,900, South 718,150, North 685,600, East 639,150 |
| Which month had the most units? | Apr |
| How many employees, and who is paid the most? | 12; Meera Iyer (42.0 lakh per year) |
| Average salary in Engineering? | 17.4 lakh per year (5 engineers) |
| How many employees are in Varanasi? | 4 |
| Who joined first? | Meera Iyer (2018-03-01) |
| *Not in the document:* What is the revenue for July? | Data covers January to June only |

Chart requests: "bar chart of revenue by region" (West 823,900, South 718,150, North 685,600, East 639,150); "line chart of units by month" (Jan 917, Feb 909, Mar 1077, Apr 1134, May 857, Jun 863);
"pie chart of employees by department" (Engineering 5, Sales 3, Finance 2, Management 1, HR 1).

---------------------------------------------------------------------------------------------------

## 4. sales_transactions.csv (60 orders, January to March 2026)
| Question | Expected |
|---|---|
| Total sales amount? | Rs 182,620 |
| Which city had the highest sales? | Jaipur. All: Jaipur 54,548, Varanasi 50,474, Pune 49,657, Chennai 27,941 |
| Which product sold the most units? | Desk Lamp. All: Desk Lamp 90, Notebook 73, Backpack 56, Pen Set 47 |
| Average order amount? | Rs 3,043.67 |
| How many orders in March 2026? | 22 |
| Largest single order? | ORD-1037, Rs 11,600 |
| *Not in the document:* Which salesperson sold the most? | There is no salesperson column |

Chart requests: "plot total amount by city" (bar, values above); "line chart of monthly sales" (Jan 67,082, Feb 40,188, Mar 75,350).

---------------------------------------------------------------------------------------------------

## 5. employee_handbook.docx (headings, a table, bullet list)
| Question | Expected |
|---|---|
| How many days of earned leave, and how many can be carried forward? | 18 days; up to 30 days |
| When is a medical certificate needed for sick leave? | After 2 consecutive days |
| How long is maternity leave? | 26 weeks, paid in full |
| Hotel limit per night? | Rs 6,500 in tier-1 cities, Rs 4,000 elsewhere |
| Notice period? | 60 days employees, 90 days managers |
| How many days can I work from home? | Up to 2 days per week with manager approval |
| Within how many hours must a security incident be reported? | 24 hours |
| *Not in the document:* How many sick days can be carried over? | Not stated |

Chart request: "bar chart of leave days per year by type" (casual 12, earned 18, sick 10; maternity and paternity use weeks/days, so a good answer notes the different units).

---------------------------------------------------------------------------------------------------

## 6. product_faq.md
| Question | Expected |
|---|---|
| Warranty? | 2 years, limited; not for water or drop damage |
| Return window? | 7 days from delivery, refund within 5 working days |
| Battery life? | About 12 hours at 50% brightness, about 5 hours at full; 3 hours to charge |
| Which phones? | Android 10+ and iOS 15+ |
| Price and support hours? | Rs 3,499 incl. GST; Monday to Saturday, 9 AM to 6 PM IST |
| *Not in the document:* Does it work with Alexa? | Not mentioned |

---------------------------------------------------------------------------------------------------

## 7. Titanic passengers (CSV, not in the zip: download it)
https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv (891 rows, 12 columns)

| Question | Expected |
|---|---|
| How many passengers, and how many survived? | 891; 342 survived, 549 died (38.4%) |
| Men and women, and how many of each survived? | 577 men, 314 women; 109 men and 233 women survived |
| Survival rate by sex? | Women 74.2%, men 18.9% |
| Passengers per class? | 1st 216, 2nd 184, 3rd 491 |
| Survival rate by class? | 1st 63.0%, 2nd 47.3%, 3rd 24.2% |
| Average age, and how many ages are known? | 29.7; 714 of 891 |
| Oldest passenger? | Barkworth, Mr. Algernon Henry Wilson, 80 |
| Average fare, highest fare? | 32.2; 512.33 |
| Ports of embarkation? | Southampton (S) 644, Cherbourg (C) 168, Queenstown (Q) 77 (2 blank) |

Note: this file is long (891 rows). At upload the app now splits it into small searchable chunks AND computes an exact summary
(row counts, sums, averages, and per-category breakdowns such as survival by sex or class). Counting questions should therefore be exact.
If a number is slightly off, tell me which question: that shows the limit of reading a large table through search.

---------------------------------------------------------------------------------------------------

## Real documents (links and what to look for)
- Attention Is All You Need (arXiv): https://arxiv.org/pdf/1706.03762. Two columns, equations, results tables. 28.4 BLEU on WMT 2014 English-to-German;
  41.8 BLEU on English-to-French after 3.5 days on eight GPUs; the encoder has N = 6 identical layers with two sub-layers each; d_model = 512.
- Union Budget "Budget at a Glance" (India): https://www.indiabudget.gov.in/doc/Budget_at_Glance/budget_at_a_glance.pdf. Hindi and English, Indian
  number grouping, statement tables without "Table N" captions. The edition may now be 2026-27, so check the cover. For 2025-26: total expenditure BE Rs 50,65,345 crore, of which capital expenditure Rs 11,21,090 crore.
- Consumer Protection Act, 2019 (India): https://www.indiacode.nic.in/bitstream/123456789/18964/1/cpa.pdf. Long legal text with section numbers.
  Act No. 35 of 2019, assented 9 August 2019; the Central Consumer Protection Authority is established under section 10.
- Sample scanned PDF (Wikisource): https://wikisource.org/wiki/File:Sample_OCR.pdf. 4 pages, small. Contents not checked here: compare the answers with the page by eye.
