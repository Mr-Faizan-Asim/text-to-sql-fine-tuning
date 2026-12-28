# Fine-tuning small language models for text-to-SQL

Two small open models, Qwen2.5-Coder 0.5B and 1.5B, fine-tuned with LoRA to turn a plain-English question into a SQL query. Trained on one free Colab T4 GPU.

![Execution accuracy before and after fine-tuning](results/accuracy.png)

| Model | Untuned | Untuned, with worked examples in the prompt | Fine-tuned | 95% interval |
|---|---|---|---|---|
| Qwen2.5-Coder 0.5B | 55.2% | 54.4% | **74.6%** | 72.7 to 76.3 |
| Qwen2.5-Coder 1.5B | 58.6% | 62.7% | **75.0%** | 73.0 to 76.8 |

These are execution accuracy on 2,000 held-out questions. Each generated query is run on that question's own small database and counts as correct only if it returns the same rows as the reference query.

**What stands out**

- The tuned 0.5B model beats the untuned 1.5B model by 12 points, even when the larger model gets worked examples.
- After tuning, the two sizes score almost the same, so the smaller one is the better choice for this task.
- For the 0.5B model, tuning fixed 452 questions and broke 66.

## Is the gain real?

| Check | 0.5B untuned | 0.5B tuned | 1.5B untuned | 1.5B tuned |
|---|---|---|---|---|
| Strict score (headline) | 55.2% | 74.6% | 58.6% | 75.0% |
| Lenient score, extra columns allowed | 55.8% | 76.2% | 59.2% | 77.5% |
| Only the 461 questions least like the training data | 46.6% | 66.8% | 51.2% | 66.6% |

- **It is not just formatting.** The gain is as large when answers with extra columns are accepted.
- **It is not just memorising.** Accuracy is lower on unfamiliar questions, but the gain there is still 15 to 20 points.
- **No test question or schema appears word for word in the training set.** 454 overlapping training rows were removed.

## Accuracy by type of query

| Type | Questions | 0.5B untuned | 0.5B tuned | 1.5B untuned | 1.5B tuned |
|---|---|---|---|---|---|
| Basic SQL | 1,040 | 72.9% | 87.4% | 77.0% | 85.8% |
| Aggregation | 492 | 40.9% | 64.6% | 36.6% | 67.7% |
| Single join | 257 | 36.6% | 68.1% | 50.6% | 72.8% |
| Subqueries | 92 | 34.8% | 53.3% | 39.1% | 45.7% |
| Window functions | 70 | 12.9% | 24.3% | 11.4% | 25.7% |
| Multiple joins | 34 | 23.5% | 50.0% | 44.1% | 64.7% |
| Set operations | 15 | 20.0% | 40.0% | 13.3% | 33.3% |

Window functions and subqueries are still weak.

## Example

Answers from the tuned 0.5B model on [examples/shop.sql](examples/shop.sql), a database it has not seen:

| Question | Generated SQL | Right? |
|---|---|---|
| Which customer spent the most in total? | `SELECT c.name, SUM(o.amount) as total_spent FROM customers c JOIN orders o ON c.id = o.customer_id GROUP BY c.name ORDER BY total_spent DESC LIMIT 1` | Yes |
| How many desks were sold to customers in London? | `SELECT COUNT(*) FROM orders o JOIN customers c ON o.customer_id = c.id WHERE o.product = 'Desk' AND c.city = 'London'` | Yes |
| What was the total sales amount per month? | `SELECT o.order_date, SUM(o.amount) as total_sales FROM orders o GROUP BY o.order_date` | No, grouped by day |
| List customers who never bought a lamp | `SELECT DISTINCT c.name FROM customers c LEFT JOIN orders o ON c.id = o.customer_id WHERE o.product IS NULL` | No, finds customers with no orders |

The 1.5B model gets the same two right and the same two wrong.

## How it works

1. **Clean the data.** [gretelai/synthetic_text_to_sql](https://huggingface.co/datasets/gretelai/synthetic_text_to_sql) has 100,000 training rows. Only rows whose reference is a read query that runs in SQLite and returns something are kept, which leaves 53,254. Of these, 15,987 are used for training and 400 for validation.
2. **Score the untuned model**, with and without three worked examples in the prompt.
3. **Fine-tune with LoRA.** Rank 16 on all attention and feed-forward layers, 2 epochs, batch size 16, learning rate 2e-4 with cosine decay, 16-bit mixed precision. This trains 8.8 million of 494 million parameters for the 0.5B model.
4. **Keep the checkpoint with the lowest validation loss**, reload it from disk and score it once on the test set.

Training took 23 minutes for the 0.5B model and 58 minutes for the 1.5B model.

![Training and validation loss](results/loss.png)

## Run it

```bash
pip install -r requirements.txt

python src/prepare.py
python src/train.py --model Qwen/Qwen2.5-Coder-0.5B-Instruct --name Qwen2.5-Coder-0.5B
python src/predict.py --adapter runs/Qwen2.5-Coder-0.5B/adapter \
    --schema examples/shop.sql --question "Which customer spent the most in total?"
```

Training needs a GPU with about 7 GB of memory for the 0.5B model and 14 GB for the 1.5B model. Use `--db my.sqlite` in place of `--schema` to ask about a SQLite file, which is opened read only. The trained adapters are too large to keep here, so train them with the commands above or open the [notebook](notebooks/fine_tuning_text_to_sql.ipynb) in Colab.

To rebuild the tables and charts from the saved answers, without a GPU:

```bash
cd results && python ../src/report.py Qwen2.5-Coder-0.5B Qwen2.5-Coder-1.5B
```

`pytest` checks the scoring code and re-runs all 2,000 saved answers for the tuned 0.5B model.

## What is here

| Path | Contents |
|---|---|
| `notebooks/` | The full run with its output |
| `src/common.py` | Running SQL safely, scoring, prompts, generation |
| `src/prepare.py` | Data cleaning and splits |
| `src/train.py` | Baseline, training and final score |
| `src/report.py`, `src/robustness.py` | Tables, charts and the two extra checks |
| `src/predict.py` | Ask a trained model a question |
| `results/` | Test questions, every model answer, scores and charts |

## Limits

- The data is synthetic, and the test questions come from the same source as the training questions. Expect lower accuracy on real company databases.
- Each test database has only a few rows, so a wrong query can sometimes return the right rows by luck.
- Some reference answers are debatable, for example whether to include the grouping column, so 100% is not reachable.
- Only read queries in SQLite are covered.
- One training run per model, so small differences between the two sizes are not meaningful.

## Credits

Base models: [Qwen2.5-Coder](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct). Data: [gretelai/synthetic_text_to_sql](https://huggingface.co/datasets/gretelai/synthetic_text_to_sql), Apache 2.0.
