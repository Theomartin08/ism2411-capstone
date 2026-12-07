"""
ISM2411 Capstone - Shipping & Delivery Analysis
Author: Theo Martin
Date:   December 6, 2026

Business Questions:
  1. Which carrier is the worst at delivering on time, and is the cheapest
     carrier per unit shipped worth it?
  2. Which warehouse is most likely to ship late, and when?
  3. How much freight did the on-time guarantees refund, and which carrier
     paid the most?
  4. Does lateness vary by product category?

AI Disclosure:helped me explain errors in my code, used as more of a debugger.
"""

import pandas as pd
import matplotlib.pyplot as plt

# ── 1. LOAD ───────────────────────────────────────────────────
data = pd.read_csv("data/capstone_shipments.csv")
print("Starting rows:", len(data))
print(data.head())

# ── 2. CLEAN ──────────────────────────────────────────────────
# Problems I found in the raw data:
#   - column names have spaces and capital letters
#   - Ship Date has two formats (2025-01-01 and 12/20/2025) plus blanks
#   - Order Value and Freight Cost are text like "$1,299.00" or "-$45.00"
#   - Carrier names have typos, extra spaces and mixed capitals
#   - Warehouse and Actual Days have blank cells
#   - 40 duplicate rows
#   - Units has a fake value of 9999 (and some zeros)

# Make column names lowercase with underscores so they are easy to type
data.columns = data.columns.str.lower().str.replace(" ", "_")

# Remove duplicate rows (a repeated shipment would be counted twice)
data = data.drop_duplicates()

# Turn ship_date into real dates. Bad dates become blank, then I drop them
# (I can't do the month question without a date)
data["ship_date"] = pd.to_datetime(data["ship_date"], format="mixed", errors="coerce")
data = data.dropna(subset=["ship_date"])

# Turn the money text into numbers by removing "$" and ","
data["order_value"] = data["order_value"].str.replace("$", "", regex=False)
data["order_value"] = data["order_value"].str.replace(",", "", regex=False)
data["order_value"] = data["order_value"].astype(float)

data["freight_cost"] = data["freight_cost"].str.replace("$", "", regex=False)
data["freight_cost"] = data["freight_cost"].str.replace(",", "", regex=False)
data["freight_cost"] = data["freight_cost"].astype(float)

# Fix carrier names: remove extra spaces, make capitals match, fix the misspelling
data["carrier"] = data["carrier"].str.split().str.join(" ")
data["carrier"] = data["carrier"].str.title()
data["carrier"] = data["carrier"].replace({"Costal Express": "Coastal Express"})

# Remove impossible unit counts (9999 is a fake value, 0 means no shipment)
data = data[data["units"] > 0]
data = data[data["units"] != 9999]

# Blank warehouse: label it "Unknown" (the shipment is still real for other questions)
data["warehouse"] = data["warehouse"].fillna("Unknown")

# Blank actual_days means the delivery was not recorded, so I can't say if it was
# late. I keep those rows for money questions but leave them out of lateness questions.
timed = data.dropna(subset=["actual_days"]).copy()

print("Rows after cleaning:", len(data))
print("Rows with a recorded delivery time:", len(timed))

# ── 3. NEW COLUMNS ────────────────────────────────────────────
# A shipment is late if it took more days than the carrier promised
timed["is_late"] = timed["actual_days"] > timed["promised_days"]
timed["month"] = timed["ship_date"].dt.month

# ── 4. QUICK SUMMARY ──────────────────────────────────────────
print("\nSummary of the clean data:")
print(data.describe())
print("\nShare of all shipments that were late:", round(timed["is_late"].mean() * 100, 1), "%")

# ── 5. QUESTION 1: Which carrier is late most, and is the cheapest worth it? ──
# Late % for each carrier
late_by_carrier = timed.groupby("carrier")["is_late"].mean() * 100
late_by_carrier = late_by_carrier.sort_values(ascending=False)

# Freight cost per unit for each carrier (only shipments where freight was charged,
# so refunds don't make a carrier look cheaper than it is)
charged = data[data["freight_cost"] > 0]
cost_by_carrier = charged.groupby("carrier")["freight_cost"].sum()
units_by_carrier = charged.groupby("carrier")["units"].sum()
cost_per_unit = cost_by_carrier / units_by_carrier

print("\nQ1: Late % by carrier")
print(late_by_carrier.round(1))
print("\nQ1: Freight cost per unit by carrier ($)")
print(cost_per_unit.round(2))

plt.figure(figsize=(8, 5))
plt.bar(late_by_carrier.index, late_by_carrier.values, color="#1f4e79")
plt.title("Late Delivery Rate by Carrier")
plt.xlabel("Carrier")
plt.ylabel("Shipments delivered late (%)")
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig("charts/q1_late_rate_by_carrier.png", dpi=150, bbox_inches="tight")
plt.show()
# Finding Q1: Gulf Parcel was late on 38.4% of its shipments vs 20.7% overall,
#  and it was also the cheapest carrier at $0.62 per unit. Coastal Express was late only 7.4% of the time but cost $1.10 per unit

# ── 6. QUESTION 2: Which warehouse ships late most, and when? ──
# Leave out the "Unknown" warehouse because we don't know where it shipped from
known = timed[timed["warehouse"] != "Unknown"]

late_by_warehouse = known.groupby("warehouse")["is_late"].mean() * 100
late_by_warehouse = late_by_warehouse.sort_values(ascending=False)
print("\nQ2: Late % by warehouse")
print(late_by_warehouse.round(1))

# Late % for each warehouse in each month
late_by_month = known.groupby(["month", "warehouse"])["is_late"].mean() * 100
late_by_month = late_by_month.unstack()
print("\nQ2: Late % by month and warehouse")
print(late_by_month.round(1))

plt.figure(figsize=(9, 5))
for warehouse_name in late_by_month.columns:
    plt.plot(late_by_month.index, late_by_month[warehouse_name], marker="o", label=warehouse_name)
plt.title("Late Delivery Rate by Warehouse and Month (2025)")
plt.xlabel("Month shipped (1 = January)")
plt.ylabel("Shipments delivered late (%)")
plt.xticks(range(1, 13))
plt.legend(title="Warehouse")
plt.tight_layout()
plt.savefig("charts/q2_late_rate_by_warehouse_month.png", dpi=150, bbox_inches="tight")
plt.show()
# Finding Q2: Dallas was the warehouse most likely to ship late at 26.3% (Atlanta was best at 17.6%),
#  and late rates rose at every warehouse in November and December, when Dallas reached 39.7%.

# ── 7. QUESTION 3: How much freight was refunded, and who paid the most? ──
# A negative freight cost means the carrier refunded the shipping
refunds = data[data["freight_cost"] < 0]
refund_by_carrier = refunds.groupby("carrier")["freight_cost"].sum().abs()
refund_by_carrier = refund_by_carrier.sort_values(ascending=False)

print("\nQ3: Total refunded: $", round(refund_by_carrier.sum(), 2),
      "across", len(refunds), "shipments")
print(refund_by_carrier.round(2))

plt.figure(figsize=(8, 5))
plt.bar(refund_by_carrier.index, refund_by_carrier.values, color="#c0504d")
plt.title("Freight Refunded Under On-Time Guarantees, by Carrier")
plt.xlabel("Carrier")
plt.ylabel("Total freight refunded (USD)")
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig("charts/q3_refunds_by_carrier.png", dpi=150, bbox_inches="tight")
plt.show()
# Finding Q3: On-time guarantees refunded $21,010.86 across 307 shipments.
#  Swift Line Freight paid the most at $14,451.77, then Coastal Express at $6,559.09,
#  and the other two carriers paid nothing.

# ── 8. QUESTION 4: Does lateness change by product category? ──
late_by_category = timed.groupby("product_category")["is_late"].mean() * 100
late_by_category = late_by_category.sort_values()
print("\nQ4: Late % by product category")
print(late_by_category.round(1))

plt.figure(figsize=(8, 5))
plt.barh(late_by_category.index, late_by_category.values, color="#4f81bd")
plt.axvline(timed["is_late"].mean() * 100, color="black", linestyle="--", label="All shipments")
plt.title("Late Delivery Rate by Product Category")
plt.xlabel("Shipments delivered late (%)")
plt.ylabel("Product category")
plt.legend()
plt.tight_layout()
plt.savefig("charts/q4_late_rate_by_category.png", dpi=150, bbox_inches="tight")
plt.show()
# Finding Q4: Late rates only ranged from 20.1% (Apparel) to 21.6% (Health & Beauty),
#  so product category does not explain late deliveries.
# ── 9. SAVE THE CLEAN DATA ────────────────────────────────────
data.to_csv("data/clean_data.csv", index=False)
print("\nCapstone complete. Clean data saved to data/clean_data.csv")
