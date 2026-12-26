import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st


# ============================================================
# ZIPPT0 NIGHT OWL — FINAL DASHBOARD
# ============================================================

st.set_page_config(
    page_title="Zippto Night Owl",
    page_icon="🌙",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

LAUNCH_DATE = pd.Timestamp("2026-09-28 00:00:00", tz="Asia/Kolkata")
FIXED_COST_NIGHTS = 56  # 28 Sep to 22 Nov 2026, inclusive

CITY_MAPPING = {
    "bengaluru": "Bengaluru",
    "bangalore": "Bengaluru",
    "blr": "Bengaluru",
    "mumbai": "Mumbai",
    "bombay": "Mumbai",
    "gurugram": "Gurugram",
    "gurgaon": "Gurugram",
    "hyderabad": "Hyderabad",
    "hyd": "Hyderabad",
}


def money(value):
    return f"₹{value:,.2f}"


def normalise_city(values):
    cleaned = values.astype("string").str.strip().str.lower()
    mapped = cleaned.map(CITY_MAPPING)
    return mapped.fillna(values.astype("string").str.strip())


def parse_timestamps(df):
    """App timestamps are IST-naive; legacy_pos timestamps are UTC."""
    df = df.copy()
    df["created_at_ist"] = pd.Series(
        pd.NaT,
        index=df.index,
        dtype="datetime64[ns, Asia/Kolkata]"
    )

    legacy_mask = df["source_system"].astype(str).str.strip().eq("legacy_pos")
    app_mask = df["source_system"].astype(str).str.strip().eq("app")

    legacy_dates = pd.to_datetime(
        df.loc[legacy_mask, "created_at"],
        errors="coerce",
        utc=True
    ).dt.tz_convert("Asia/Kolkata")

    app_dates = pd.to_datetime(
        df.loc[app_mask, "created_at"],
        errors="coerce"
    )
    if app_dates.dt.tz is None:
        app_dates = app_dates.dt.tz_localize(
            "Asia/Kolkata",
            ambiguous="NaT",
            nonexistent="NaT"
        )
    else:
        app_dates = app_dates.dt.tz_convert("Asia/Kolkata")

    df.loc[legacy_mask, "created_at_ist"] = legacy_dates
    df.loc[app_mask, "created_at_ist"] = app_dates
    return df


def find_experiment_column(assignment):
    """Find the assignment field containing Free Delivery and Control."""
    for col in assignment.columns:
        if col == "customer_id":
            continue
        vals = assignment[col].dropna().astype(str).str.strip().str.lower()
        if vals.str.contains("free").any() and vals.str.contains("control").any():
            return col
    return None


@st.cache_data
def load_and_prepare_data():
    raw_orders = pd.read_csv(DATA_DIR / "orders.csv")
    customers = pd.read_csv(DATA_DIR / "customers.csv")
    stores = pd.read_csv(DATA_DIR / "stores.csv")
    assignment = pd.read_csv(DATA_DIR / "experiment_assignment.csv")
    rider_cost = pd.read_csv(DATA_DIR / "cost_rider_by_hour.csv")

    with open(DATA_DIR / "cost_sheet.json", "r", encoding="utf-8") as f:
        cost_settings = json.load(f)

    # Duplicate audit, before removing anything.
    exact_duplicate_rows = int(raw_orders.duplicated().sum())
    after_exact = raw_orders.drop_duplicates().copy()
    repeated_order_id_rows = int(after_exact.duplicated(subset=["order_id"]).sum())
    total_duplicate_rows_removed = exact_duplicate_rows + repeated_order_id_rows

    # Apply the same cleaning sequence used in the validated notebook.
    orders = after_exact.drop_duplicates(
        subset=["order_id"],
        keep="first"
    ).copy()

    orders["city"] = normalise_city(orders["city"])
    stores["city"] = normalise_city(stores["city"])
    customers["city"] = normalise_city(customers["city"])

    orders = parse_timestamps(orders)

    is_test = (
        orders["is_test"].astype(str).str.strip().str.lower()
        .isin(["true", "1", "yes"])
    )
    orders = orders.loc[~is_test].copy()

    stores["night_enabled"] = (
        stores["night_enabled"].astype(str).str.strip().str.lower()
        .isin(["true", "1", "yes"])
    )

    rider_cost["hour"] = pd.to_numeric(rider_cost["hour"], errors="coerce")
    rider_cost["rider_cost_per_order"] = pd.to_numeric(
        rider_cost["rider_cost_per_order"],
        errors="coerce"
    )

    orders["gmv"] = pd.to_numeric(orders["gmv"], errors="coerce").fillna(0)
    orders["discount"] = pd.to_numeric(
        orders["discount"], errors="coerce"
    ).fillna(0)
    orders["delivery_fee"] = pd.to_numeric(
        orders["delivery_fee"], errors="coerce"
    ).fillna(0)

    delivered_all = orders.loc[
        orders["status"].eq("DELIVERED")
        & orders["created_at_ist"].notna()
    ].copy()

    delivered = delivered_all.loc[
        delivered_all["created_at_ist"] >= LAUNCH_DATE
    ].copy()

    delivered["hour"] = delivered["created_at_ist"].dt.hour
    delivered = delivered.merge(
        rider_cost[["hour", "rider_cost_per_order"]],
        on="hour",
        how="left"
    )
    delivered["rider_cost_per_order"] = (
        delivered["rider_cost_per_order"].fillna(34.0)
    )

    gross_margin = float(cost_settings.get("gross_margin_on_goods", 0.22))
    packaging_cost = float(cost_settings.get("packaging_cost_per_order", 7.0))
    night_store_cost = float(
        cost_settings.get("night_store_cost_per_store_per_night_inr", 2300.0)
    )

    delivered["net_revenue"] = (
        gross_margin * (delivered["gmv"] - delivered["discount"])
        + delivered["delivery_fee"]
    )
    delivered["contribution_before_store_cost"] = (
        delivered["net_revenue"]
        - delivered["rider_cost_per_order"]
        - packaging_cost
    )
    delivered["is_night"] = delivered["created_at_ist"].dt.hour.lt(4)

    night_orders = delivered.loc[delivered["is_night"]].copy()
    day_orders = delivered.loc[~delivered["is_night"]].copy()

    # Match each refund row to its original delivered order.
    refunds = orders.loc[orders["status"].eq("REFUNDED")].copy()
    refunds["original_order_id"] = (
        refunds["order_id"].astype(str).str.replace(r"-R$", "", regex=True)
    )

    original_lookup = delivered[
        ["order_id", "city", "is_night", "gmv"]
    ].rename(columns={
        "city": "original_city",
        "gmv": "original_gmv"
    })

    matched_refunds = refunds.merge(
        original_lookup,
        left_on="original_order_id",
        right_on="order_id",
        how="inner"
    )
    matched_refunds["refund_amount"] = matched_refunds["gmv"].abs()

    # Fixed costs cover every calendar store-night in the stated launch period,
    # including store-nights with no orders.
    night_store_count = int(stores["night_enabled"].sum())
    total_fixed_night_cost = (
        night_store_count * FIXED_COST_NIGHTS * night_store_cost
    )

    # City-wise net GMV: delivered GMV plus the negative refund GMV.
    delivered_city_gmv = (
        delivered.groupby("city")["gmv"].sum().rename("Delivered GMV")
    )
    refund_city_gmv = (
        matched_refunds.groupby("original_city")["gmv"].sum()
        .rename("Refund GMV")
    )
    refund_city_gmv.index.name = "city"
    net_gmv_city = pd.concat(
        [delivered_city_gmv, refund_city_gmv],
        axis=1
    ).fillna(0)
    net_gmv_city["Net GMV"] = (
        net_gmv_city["Delivered GMV"] + net_gmv_city["Refund GMV"]
    )
    net_gmv_city = (
        net_gmv_city.sort_values("Net GMV", ascending=False)
        .reset_index()
    )

    # Experiment assignment column.
    experiment_column = find_experiment_column(assignment)

    # Raw timestamp / duplicate audit values.
    raw_timestamp_text = raw_orders["created_at"].astype(str).str.strip()
    utc_timestamp_rows = int(raw_timestamp_text.str.endswith("Z").sum())

    return {
        "raw_orders": raw_orders,
        "orders": orders,
        "customers": customers,
        "stores": stores,
        "assignment": assignment,
        "delivered": delivered,
        "night_orders": night_orders,
        "day_orders": day_orders,
        "refunds": refunds,
        "matched_refunds": matched_refunds,
        "net_gmv_city": net_gmv_city,
        "night_store_count": night_store_count,
        "total_fixed_night_cost": total_fixed_night_cost,
        "night_store_cost": night_store_cost,
        "exact_duplicate_rows": exact_duplicate_rows,
        "repeated_order_id_rows": repeated_order_id_rows,
        "total_duplicate_rows_removed": total_duplicate_rows_removed,
        "utc_timestamp_rows": utc_timestamp_rows,
        "experiment_column": experiment_column,
        "gross_margin": gross_margin,
        "packaging_cost": packaging_cost,
    }


try:
    data = load_and_prepare_data()
except Exception as exc:
    st.error(f"Could not load or prepare the project data: {exc}")
    st.stop()

raw_orders = data["raw_orders"]
customers = data["customers"]
stores = data["stores"]
assignment = data["assignment"]
delivered = data["delivered"]
night_orders = data["night_orders"]
day_orders = data["day_orders"]
matched_refunds = data["matched_refunds"]
net_gmv_city = data["net_gmv_city"]

NIGHT_STORE_COST = data["night_store_cost"]
FIXED_COST_NIGHTS = 56


# ============================================================
# SIDEBAR FILTER
# ============================================================

st.sidebar.header("Dashboard filters")
city_options = ["All Cities"] + sorted(
    delivered["city"].dropna().unique().tolist()
)
selected_city = st.sidebar.selectbox("Select city", city_options)

if selected_city == "All Cities":
    selected_night = night_orders.copy()
    selected_day = day_orders.copy()
    selected_delivered = delivered.copy()
    selected_refunds = matched_refunds.copy()
    selected_stores = stores.loc[stores["night_enabled"]].copy()
else:
    selected_night = night_orders.loc[
        night_orders["city"].eq(selected_city)
    ].copy()
    selected_day = day_orders.loc[
        day_orders["city"].eq(selected_city)
    ].copy()
    selected_delivered = delivered.loc[
        delivered["city"].eq(selected_city)
    ].copy()
    selected_refunds = matched_refunds.loc[
        matched_refunds["original_city"].eq(selected_city)
    ].copy()
    selected_stores = stores.loc[
        stores["night_enabled"] & stores["city"].eq(selected_city)
    ].copy()

selected_store_cost = (
    len(selected_stores) * FIXED_COST_NIGHTS * NIGHT_STORE_COST
)
selected_contribution_before_fixed = (
    selected_night["contribution_before_store_cost"].sum()
)
selected_final_contribution = (
    selected_contribution_before_fixed - selected_store_cost
)


# ============================================================
# DASHBOARD HEADER
# ============================================================

st.title("🌙 Zippto Night Owl")
st.subheader("Are late-night orders making or losing money?")
st.caption(
    "Late night = 00:00–04:00 IST | "
    "Launch date = 28 September 2026"
)
st.caption(f"Current dashboard scope: {selected_city}")


# ============================================================
# 1. NIGHT PERFORMANCE
# ============================================================

st.header("1. Night performance")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Night orders", f"{len(selected_night):,}")
c2.metric("Night GMV", money(selected_night["gmv"].sum()))
selected_aov = (
    selected_night["gmv"].mean() if len(selected_night) else 0
)
c3.metric("Night average order value", money(selected_aov))

selected_total_orders = len(selected_night) + len(selected_day)
selected_night_share = (
    len(selected_night) / selected_total_orders * 100
    if selected_total_orders else 0
)
c4.metric("Night order share", f"{selected_night_share:.2f}%")

c1, c2, c3 = st.columns(3)
c1.metric(
    "Contribution before fixed cost",
    money(selected_contribution_before_fixed)
)
c2.metric("Night store fixed cost", money(selected_store_cost))
c3.metric("Final night contribution", money(selected_final_contribution))

st.caption(
    f"Fixed cost = {len(selected_stores)} night-enabled stores × "
    f"{FIXED_COST_NIGHTS} calendar nights × "
    f"{money(NIGHT_STORE_COST)} per store-night. "
    "Zero-order store-nights are included."
)


# ============================================================
# 2. NIGHT VS DAY
# ============================================================

st.header("2. Night vs Day comparison")

comparison = pd.DataFrame({
    "Period": ["Night", "Day"],
    "Orders": [len(selected_night), len(selected_day)],
    "GMV": [selected_night["gmv"].sum(), selected_day["gmv"].sum()],
    "AOV": [
        selected_night["gmv"].mean() if len(selected_night) else 0,
        selected_day["gmv"].mean() if len(selected_day) else 0
    ],
    "Contribution before fixed cost per order": [
        selected_night["contribution_before_store_cost"].mean()
        if len(selected_night) else 0,
        selected_day["contribution_before_store_cost"].mean()
        if len(selected_day) else 0
    ]
})
st.dataframe(
    comparison.style.format({
        "GMV": "₹{:,.2f}",
        "AOV": "₹{:,.2f}",
        "Contribution before fixed cost per order": "₹{:,.2f}"
    }),
    use_container_width=True,
    hide_index=True
)

night_aov = comparison.loc[0, "AOV"]
day_aov = comparison.loc[1, "AOV"]
if day_aov:
    aov_difference = (day_aov - night_aov) / day_aov * 100
    st.write(f"Night AOV is **{aov_difference:.2f}% lower** than Day AOV.")


# ============================================================
# 3. CITY-WISE NIGHT PROFITABILITY
# ============================================================

st.header("3. City-wise night profitability")

city_rows = []
for city in sorted(night_orders["city"].dropna().unique()):
    city_night = night_orders.loc[night_orders["city"].eq(city)]
    city_store_count = int(
        (stores["night_enabled"] & stores["city"].eq(city)).sum()
    )
    city_fixed_cost = (
        city_store_count * FIXED_COST_NIGHTS * NIGHT_STORE_COST
    )
    before_fixed = city_night["contribution_before_store_cost"].sum()
    final_contribution = before_fixed - city_fixed_cost
    city_rows.append({
        "City": city,
        "Night orders": len(city_night),
        "Contribution before fixed cost": before_fixed,
        "Fixed store cost": city_fixed_cost,
        "Final contribution": final_contribution,
        "Contribution per night order": (
            final_contribution / len(city_night) if len(city_night) else 0
        )
    })

city_summary = pd.DataFrame(city_rows).sort_values("Final contribution")
st.bar_chart(
    city_summary.set_index("City")["Final contribution"],
    horizontal=True
)
st.dataframe(
    city_summary.style.format({
        "Contribution before fixed cost": "₹{:,.2f}",
        "Fixed store cost": "₹{:,.2f}",
        "Final contribution": "₹{:,.2f}",
        "Contribution per night order": "₹{:,.2f}"
    }),
    use_container_width=True,
    hide_index=True
)


# ============================================================
# 4. NET GMV BY CITY — QUESTION 2
# ============================================================

st.header("4. Net GMV by city since launch")
st.caption(
    "Net GMV = delivered GMV plus negative refund GMV. "
    "Refunds are attributed to the original delivered order's city."
)
st.dataframe(
    net_gmv_city.style.format({
        "Delivered GMV": "₹{:,.2f}",
        "Refund GMV": "₹{:,.2f}",
        "Net GMV": "₹{:,.2f}"
    }),
    use_container_width=True,
    hide_index=True
)


# ============================================================
# 5. SELECTED CITY PERFORMANCE
# ============================================================

st.header("5. Selected city performance")
c1, c2, c3 = st.columns(3)
c1.metric("Night orders", f"{len(selected_night):,}")
c2.metric("Night GMV", money(selected_night["gmv"].sum()))
c3.metric(
    "Contribution before fixed cost",
    money(selected_contribution_before_fixed)
)
st.write(
    "Final contribution after fixed store costs: "
    f"**{money(selected_final_contribution)}**"
)


# ============================================================
# 6. NIGHT ORDERS BY HOUR
# ============================================================

st.header("6. Night orders by hour")
hourly = (
    selected_night.assign(hour=selected_night["created_at_ist"].dt.hour)
    .groupby("hour")
    .size()
    .reindex([0, 1, 2, 3], fill_value=0)
    .rename("Orders")
    .rename_axis("Hour")
    .reset_index()
)
hourly["Hour"] = hourly["Hour"].map(lambda h: f"{h:02d}:00")
st.bar_chart(hourly, x="Hour", y="Orders")


# ============================================================
# 7. DELIVERY PERFORMANCE
# ============================================================

st.header("7. Delivery performance")
delivery_data = selected_delivered.copy()
delivery_data["on_time"] = (
    delivery_data["delivered_minutes"] <= delivery_data["promised_minutes"]
)
delivery_summary = (
    delivery_data.groupby("is_night")
    .agg(
        Orders=("order_id", "count"),
        On_time_orders=("on_time", "sum")
    )
    .reset_index()
)
delivery_summary["Period"] = np.where(
    delivery_summary["is_night"], "Night", "Day"
)
delivery_summary["On-time rate (%)"] = (
    delivery_summary["On_time_orders"] / delivery_summary["Orders"] * 100
)
delivery_summary = delivery_summary[
    ["Period", "Orders", "On_time_orders", "On-time rate (%)"]
]
st.dataframe(
    delivery_summary.style.format({"On-time rate (%)": "{:.2f}%"}),
    use_container_width=True,
    hide_index=True
)


# ============================================================
# 8. REFUND ANALYSIS
# ============================================================

st.header("8. Refund analysis")
refund_summary_rows = []
for period, is_night in [("Night", True), ("Day", False)]:
    period_refunds = selected_refunds.loc[
        selected_refunds["is_night"].eq(is_night)
    ]
    period_delivered = selected_night if is_night else selected_day
    refunded_gmv = period_refunds["refund_amount"].sum()
    delivered_gmv = period_delivered["gmv"].sum()
    refund_summary_rows.append({
        "Period": period,
        "Matched refund records": len(period_refunds),
        "Refunded GMV": refunded_gmv,
        "Delivered GMV": delivered_gmv,
        "Refund rate (%)": (
            refunded_gmv / delivered_gmv * 100 if delivered_gmv else 0
        )
    })

refund_summary = pd.DataFrame(refund_summary_rows)
st.dataframe(
    refund_summary.style.format({
        "Refunded GMV": "₹{:,.2f}",
        "Delivered GMV": "₹{:,.2f}",
        "Refund rate (%)": "{:.2f}%"
    }),
    use_container_width=True,
    hide_index=True
)
st.caption(
    "Refunds are matched to original delivered orders. "
    "The original order timestamp determines Night or Day classification."
)


# ============================================================
# 9. NIGHT CUSTOMER BEHAVIOUR
# ============================================================

st.header("9. Night customer behaviour")
night_customer_ids = set(selected_night["customer_id"].dropna().unique())
day_customer_ids = set(selected_day["customer_id"].dropna().unique())
both_customer_ids = night_customer_ids.intersection(day_customer_ids)
night_only_ids = night_customer_ids - day_customer_ids

c1, c2, c3 = st.columns(3)
c1.metric("Night customers", f"{len(night_customer_ids):,}")
c2.metric("Night and Day customers", f"{len(both_customer_ids):,}")
c3.metric("Night-only customers", f"{len(night_only_ids):,}")

overlap_pct = (
    len(both_customer_ids) / len(night_customer_ids) * 100
    if night_customer_ids else 0
)
st.write(f"**{overlap_pct:.1f}%** of night customers also ordered during the day.")

customer_night_counts = selected_night.groupby("customer_id").size()
repeat_rate = (
    (customer_night_counts >= 2).mean() * 100
    if len(customer_night_counts) else 0
)
st.metric("Night customer repeat rate", f"{repeat_rate:.2f}%")


# ============================================================
# 10. WEEKLY NIGHT ORDER TREND
# ============================================================

st.header("10. Weekly night order trend")
weekly = selected_night.copy()
if len(weekly):
    weekly["week_start"] = (
        weekly["created_at_ist"]
        .dt.tz_localize(None)
        .dt.to_period("W-SUN")
        .apply(lambda p: p.start_time)
    )
    weekly_summary = (
        weekly.groupby("week_start")
        .size()
        .rename("Night orders")
        .reset_index()
        .sort_values("week_start")
    )
    weekly_summary["Week"] = weekly_summary["week_start"].dt.strftime("%d %b %Y")
    st.bar_chart(
        weekly_summary.set_index("week_start")["Night orders"]
    )
    st.dataframe(
        weekly_summary[["Week", "Night orders"]],
        use_container_width=True,
        hide_index=True
    )
else:
    st.info("No night orders are available for this selection.")


# ============================================================
# 11. FREE DELIVERY EXPERIMENT
# ============================================================

st.header("11. Free delivery experiment")
experiment_column = data["experiment_column"]

if experiment_column is None:
    st.warning(
        "Could not identify the assignment group column. "
        "Check experiment_assignment.csv."
    )
else:
    # Assignment is the base table: all assigned users remain in the analysis,
    # including customers with zero delivered orders.
    assigned = assignment[["customer_id", experiment_column]].drop_duplicates(
        subset=["customer_id"]
    ).copy()

    customer_city = customers[["customer_id", "city"]].drop_duplicates(
        subset=["customer_id"]
    )
    assigned = assigned.merge(
        customer_city,
        on="customer_id",
        how="left"
    )

    if selected_city != "All Cities":
        assigned = assigned.loc[assigned["city"].eq(selected_city)].copy()

    experiment_orders = delivered[
        ["customer_id", "order_id", "gmv", "contribution_before_store_cost", "is_night"]
    ].merge(
        assigned[["customer_id", experiment_column]],
        on="customer_id",
        how="inner"
    )

    customer_metrics = (
        experiment_orders.groupby(["customer_id", experiment_column])
        .agg(
            delivered_orders=("order_id", "count"),
            GMV=("gmv", "sum"),
            contribution=("contribution_before_store_cost", "sum"),
            night_orders=("is_night", "sum")
        )
        .reset_index()
    )

    experiment_customer = assigned[
        ["customer_id", experiment_column]
    ].merge(
        customer_metrics,
        on=["customer_id", experiment_column],
        how="left"
    )

    for col in ["delivered_orders", "GMV", "contribution", "night_orders"]:
        experiment_customer[col] = experiment_customer[col].fillna(0)

    experiment_summary = (
        experiment_customer.groupby(experiment_column)
        .agg(
            Assigned_customers=("customer_id", "nunique"),
            Active_customers=("delivered_orders", lambda x: int((x > 0).sum())),
            Average_orders_per_assigned_customer=("delivered_orders", "mean"),
            Average_GMV_per_assigned_customer=("GMV", "mean"),
            Average_contribution_per_assigned_customer=("contribution", "mean"),
            Average_night_orders_per_assigned_customer=("night_orders", "mean")
        )
        .reset_index()
    )
    st.dataframe(
        experiment_summary.style.format({
            "Average_GMV_per_assigned_customer": "₹{:,.2f}",
            "Average_contribution_per_assigned_customer": "₹{:,.2f}",
            "Average_orders_per_assigned_customer": "{:.4f}",
            "Average_night_orders_per_assigned_customer": "{:.4f}"
        }),
        use_container_width=True,
        hide_index=True
    )

    group_labels = experiment_customer[experiment_column].dropna().astype(str).unique()
    free_group = next((g for g in group_labels if "free" in g.lower()), None)
    control_group = next((g for g in group_labels if "control" in g.lower()), None)

    if free_group is not None and control_group is not None:
        free_rows = experiment_customer[
            experiment_customer[experiment_column].astype(str).eq(free_group)
        ]
        control_rows = experiment_customer[
            experiment_customer[experiment_column].astype(str).eq(control_group)
        ]

        contribution_difference = (
            free_rows["contribution"].mean()
            - control_rows["contribution"].mean()
        )

        c1, c2 = st.columns(2)
        c1.metric(
            "Contribution per assigned customer (Free − Control)",
            money(contribution_difference)
        )

        try:
            from scipy.stats import ttest_ind
            test_result = ttest_ind(
                free_rows["contribution"],
                control_rows["contribution"],
                equal_var=False,
                nan_policy="omit"
            )
            c2.metric("Welch's t-test p-value", f"{test_result.pvalue:.6f}")
            if test_result.pvalue < 0.05:
                st.write("The difference is statistically significant at the 5% level.")
            else:
                st.write("The difference is not statistically significant at the 5% level.")
        except Exception as exc:
            st.info(f"Statistical test could not be calculated: {exc}")

        free_night_avg = free_rows["night_orders"].mean()
        control_night_avg = control_rows["night_orders"].mean()
        night_lift = (
            (free_night_avg - control_night_avg) / control_night_avg * 100
            if control_night_avg else 0
        )

        c1, c2, c3 = st.columns(3)
        c1.metric("Control night orders / assigned customer", f"{control_night_avg:.4f}")
        c2.metric("Free-delivery night orders / assigned customer", f"{free_night_avg:.4f}")
        c3.metric("Night-order lift", f"{night_lift:.2f}%")

        st.caption(
            "All assigned customers are included, including those with zero orders. "
            "Experiment contribution is before fixed night store costs and before refund adjustments. "
            "Night-order lift is descriptive; no significance test is shown for this metric."
        )
    else:
        st.warning("Could not identify both the Free Delivery and Control groups.")


# ============================================================
# 12. DATA QUALITY AUDIT
# ============================================================

st.header("12. Data quality and cleaning audit")
audit = pd.DataFrame({
    "Measure": [
        "Exact duplicate rows removed",
        "Additional repeated order-ID rows removed",
        "Total duplicate rows removed",
        "Raw rows with UTC timestamps (ending in Z)"
    ],
    "Count": [
        data["exact_duplicate_rows"],
        data["repeated_order_id_rows"],
        data["total_duplicate_rows_removed"],
        data["utc_timestamp_rows"]
    ]
})
st.dataframe(audit, use_container_width=True, hide_index=True)


# ============================================================
# BUSINESS CONCLUSION
# ============================================================

st.header("Business conclusion")
if selected_final_contribution < 0:
    st.error(
        "Night operations are currently loss-making after fixed store costs: "
        f"{money(selected_final_contribution)}."
    )
else:
    st.success(
        "Night operations are currently profitable after fixed store costs: "
        f"{money(selected_final_contribution)}."
    )

st.subheader("Recommendations")
st.markdown("""
- Review night operations city by city, prioritising the weakest contribution per order.
- Improve order economics through basket-size and margin improvements.
- Investigate the higher night refund rate.
- Do not roll out free delivery unchanged when it reduces contribution per assigned customer.
- Test targeted promotions, minimum basket thresholds, and margin protections.
- Continue tracking contribution after fixed night store costs.
""")

st.subheader("Important interpretation notes")
st.markdown("""
- Night means orders placed from 00:00 up to, but not including, 04:00 IST.
- Launch date is 28 September 2026, 00:00 IST.
- App timestamps are treated as IST; legacy POS timestamps are converted from UTC to IST.
- Net GMV subtracts matched refunds from delivered GMV and attributes refunds to the original order's city.
- Fixed night store costs include all 56 calendar nights in the analysis period, including store-nights with no orders.
- Experiment contribution is before fixed night store costs and before refund adjustments.
- Experiment averages include all assigned customers, including customers with zero orders.
- Customer overlap does not prove that night orders replace day orders.
""")

st.divider()
st.caption(
    "Zippto Night Owl | Data analysis project | "
    "Based on supplied project data and cost assumptions."
)
