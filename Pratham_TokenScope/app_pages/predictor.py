import streamlit as st
import pandas as pd

from app_pages.shared import data, model
from src.core import predict_tokens


# --------------------------------------------------
# CUSTOM NOTIFICATION BOXES
# --------------------------------------------------

def show_notice(message, status="success"):

    styles = {
        "success": {
            "background": "#DCE6F7",
            "text": "#19345B",
            "border": "#4F8CFF"
        },
        "warning": {
            "background": "#E8E2F8",
            "text": "#30245A",
            "border": "#8B78D6"
        }
    }

    style = styles[status]

    st.markdown(
        f"""
        <div style="
            background-color: {style['background']};
            color: {style['text']};
            border-left: 5px solid {style['border']};
            padding: 15px 20px;
            border-radius: 10px;
            margin: 10px 0;
            font-weight: 600;
            font-size: 16px;
        ">
            {message}
        </div>
        """,
        unsafe_allow_html=True
    )


# --------------------------------------------------
# MODEL PRICING DATABASE
# Prices in USD per 1 million tokens
# --------------------------------------------------

MODEL_PRICES = {

    # OpenAI
    "GPT-6.1 Sol": {
        "company": "OpenAI",
        "input": 1.00,
        "output": 5.00
    },

    "GPT-6 Astra": {
        "company": "OpenAI",
        "input": 5.00,
        "output": 25.00
    },

    # Anthropic
    "Claude Sonnet 5": {
        "company": "Anthropic",
        "input": 2.00,
        "output": 10.00
    },

    "Claude Opus 5": {
        "company": "Anthropic",
        "input": 5.00,
        "output": 25.00
    },

    # Google
    "Gemini 3.8 Flash": {
        "company": "Google",
        "input": 0.75,
        "output": 3.75
    },

    "Gemini 3.5 Flash-Lite": {
        "company": "Google",
        "input": 0.30,
        "output": 2.50
    },

    # DeepSeek
    "DeepSeek Flash": {
        "company": "DeepSeek",
        "input": 0.30,
        "output": 1.20
    },

    "DeepSeek V4 Pro": {
        "company": "DeepSeek",
        "input": 1.32,
        "output": 3.96
    },

    # xAI
    "Grok 4.7": {
        "company": "xAI",
        "input": 2.00,
        "output": 6.00
    },

    "Grok 4.6": {
        "company": "xAI",
        "input": 2.00,
        "output": 6.00
    }
}


# --------------------------------------------------
# EXPECTED RESPONSE LENGTH RATIOS
# --------------------------------------------------

OUTPUT_LENGTH_RATIOS = {
    "Short": 0.5,
    "Medium": 1.0,
    "Long": 2.0
}


# --------------------------------------------------
# LOAD PROJECT DATA
# --------------------------------------------------

df = data()

st.title("Token Predictor", icon=":material/psychology:")

st.write(
    "Enter your text, select your language, tokenizer and AI models "
    "to estimate token usage and API costs."
)


# --------------------------------------------------
# CUSTOMER INPUT
# --------------------------------------------------

st.subheader("Enter your text")

text = st.text_area(
    "Enter your sentence or prompt",
    placeholder="Example: Explain artificial intelligence in simple words.",
    height=120
)


# --------------------------------------------------
# LANGUAGE AND TOKENIZER SELECTION
# --------------------------------------------------

col1, col2 = st.columns(2)

with col1:

    language = st.selectbox(
        "Select language",
        options=sorted(df["language"].dropna().unique())
    )

with col2:

    available_tokenizers = sorted(
        df["tokenizer"].dropna().unique()
    )

    tokenizer = st.selectbox(
        "Select tokenizer",
        options=available_tokenizers,
        index=(
            available_tokenizers.index("o200k_base")
            if "o200k_base" in available_tokenizers
            else 0
        )
    )


# --------------------------------------------------
# EXPECTED AI RESPONSE LENGTH
# --------------------------------------------------

st.subheader("Expected AI response")

response_length = st.selectbox(
    "How long should the expected AI response be?",
    options=["Short", "Medium", "Long"],
    index=1
)


# --------------------------------------------------
# MONTHLY USAGE
# --------------------------------------------------

st.subheader("Monthly usage")

col1, col2 = st.columns(2)

with col1:

    monthly_requests = st.number_input(
        "Expected requests per month",
        min_value=1,
        value=100000,
        step=1000
    )

with col2:

    monthly_budget = st.number_input(
        "Monthly budget (USD)",
        min_value=0.0,
        value=50.0,
        step=5.0
    )


# --------------------------------------------------
# AI MODEL SELECTION
# --------------------------------------------------

st.subheader("Choose AI models")

selected_models = st.multiselect(
    "Select the AI models you want to compare",
    options=list(MODEL_PRICES.keys()),
    default=[],
    placeholder="Choose one or more AI models"
)

st.caption(
    "You can select one model or multiple models. "
    "Only your selected models will be included in the comparison."
)


# --------------------------------------------------
# PREDICTION BUTTON
# --------------------------------------------------

if st.button(
    "Predict & Estimate",
    type="primary",
    use_container_width=True
):

    # ----------------------------------------------
    # INPUT VALIDATION
    # ----------------------------------------------

    if not text.strip():

        st.error("Please enter a sentence or prompt.")

    elif not selected_models:

        st.error("Please select at least one AI model.")

    else:

        # ------------------------------------------
        # GET SCRIPT FOR SELECTED LANGUAGE
        # ------------------------------------------

        language_rows = df[df["language"] == language]

        if language_rows.empty:

            st.error("Language information is not available.")
            st.stop()

        script = language_rows["script"].mode().iloc[0]


        # ------------------------------------------
        # PREDICT INPUT TOKENS
        # ------------------------------------------

        input_tokens = predict_tokens(
            model(),
            text,
            language,
            script,
            tokenizer
        )

        input_tokens = max(0, int(round(input_tokens)))


        # ------------------------------------------
        # ESTIMATE AI RESPONSE TOKENS
        # ------------------------------------------

        output_ratio = OUTPUT_LENGTH_RATIOS[response_length]

        output_tokens = int(
            round(input_tokens * output_ratio)
        )

        total_tokens = input_tokens + output_tokens


        # ------------------------------------------
        # MONTHLY TOKEN USAGE
        # ------------------------------------------

        monthly_input_tokens = input_tokens * monthly_requests

        monthly_output_tokens = output_tokens * monthly_requests

        monthly_total_tokens = (
            monthly_input_tokens + monthly_output_tokens
        )

        yearly_total_tokens = monthly_total_tokens * 12


        # ------------------------------------------
        # DISPLAY TOKEN PREDICTION
        # ------------------------------------------

        st.divider()

        st.header("Prediction results")

        st.caption(
            f"Language: {language} | "
            f"Tokenizer: {tokenizer} | "
            f"Response length: {response_length}"
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Predicted Input Tokens",
            f"{input_tokens:,}"
        )

        col2.metric(
            "Estimated AI Response Tokens",
            f"{output_tokens:,}"
        )

        col3.metric(
            "Total Tokens per Request",
            f"{total_tokens:,}"
        )


        # ------------------------------------------
        # MONTHLY TOKEN USAGE
        # ------------------------------------------

        st.subheader("Monthly token usage")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Monthly Input Tokens",
            f"{monthly_input_tokens:,}"
        )

        col2.metric(
            "Monthly AI Response Tokens",
            f"{monthly_output_tokens:,}"
        )

        col3.metric(
            "Monthly Total Tokens",
            f"{monthly_total_tokens:,}"
        )


        # ------------------------------------------
        # MODEL COST COMPARISON
        # ------------------------------------------

        st.divider()

        st.header("AI model cost comparison")

        results = []

        for model_name in selected_models:

            pricing = MODEL_PRICES[model_name]

            input_price = pricing["input"]
            output_price = pricing["output"]

            input_cost = (
                monthly_input_tokens / 1_000_000
            ) * input_price

            output_cost = (
                monthly_output_tokens / 1_000_000
            ) * output_price

            monthly_cost = input_cost + output_cost

            yearly_cost = monthly_cost * 12

            cost_per_request = (
                monthly_cost / monthly_requests
            )

            results.append({

                "AI Model": model_name,

                "Company": pricing["company"],

                "Input Cost ($)": input_cost,

                "Output Cost ($)": output_cost,

                "Monthly Cost ($)": monthly_cost,

                "Yearly Cost ($)": yearly_cost,

                "Cost Per Request ($)": cost_per_request

            })


        results_df = pd.DataFrame(results)

        results_df = results_df.sort_values(
            by="Monthly Cost ($)"
        ).reset_index(drop=True)


        st.dataframe(
            results_df.style.format({

                "Input Cost ($)": "${:.6f}",

                "Output Cost ($)": "${:.6f}",

                "Monthly Cost ($)": "${:.4f}",

                "Yearly Cost ($)": "${:.4f}",

                "Cost Per Request ($)": "${:.8f}"

            }),
            use_container_width=True,
            hide_index=True
        )


        # ------------------------------------------
        # CHEAPEST MODEL FINDER
        # ------------------------------------------

        st.subheader("Cheapest AI model")

        cheapest_model = results_df.iloc[0]

        show_notice(
            f"<strong>{cheapest_model['AI Model']}</strong> "
            f"has the lowest estimated monthly cost: "
            f"<strong>${cheapest_model['Monthly Cost ($)']:.4f}</strong>",
            status="success"
        )


        # ------------------------------------------
        # MONTHLY BUDGET PLANNER
        # ------------------------------------------

        st.divider()

        st.header("Monthly budget planner")

        for _, row in results_df.iterrows():

            model_name = row["AI Model"]

            monthly_cost = row["Monthly Cost ($)"]

            if monthly_cost <= monthly_budget:

                show_notice(
                    f"{model_name}: Within your monthly budget.",
                    status="success"
                )

            else:

                show_notice(
                    f"{model_name}: Exceeds your monthly budget "
                    f"by ${monthly_cost - monthly_budget:.4f}.",
                    status="warning"
                )


        # ------------------------------------------
        # COST BREAKDOWN
        # ------------------------------------------

        st.divider()

        st.header("Cost breakdown")

        st.write(
            "The following table compares input and output costs "
            "for each selected AI model."
        )

        cost_breakdown = results_df[

            [
                "AI Model",
                "Company",
                "Input Cost ($)",
                "Output Cost ($)",
                "Monthly Cost ($)"
            ]

        ]

        st.dataframe(
            cost_breakdown.style.format({

                "Input Cost ($)": "${:.6f}",

                "Output Cost ($)": "${:.6f}",

                "Monthly Cost ($)": "${:.4f}"

            }),
            use_container_width=True,
            hide_index=True
        )


        # ------------------------------------------
        # COST VISUALIZATIONS
        # ------------------------------------------

        st.divider()

        st.header("Cost visualizations")


        # GRAPH 1: MONTHLY VS YEARLY COST

        st.subheader("1. Monthly vs yearly API cost")

        monthly_yearly_df = results_df[

            ["AI Model", "Monthly Cost ($)", "Yearly Cost ($)"]

        ].set_index("AI Model")

        st.bar_chart(
            monthly_yearly_df,
            use_container_width=True
        )


        # GRAPH 2: MONTHLY API COST

        st.subheader("2. Monthly API cost comparison")

        monthly_cost_df = results_df[

            ["AI Model", "Monthly Cost ($)"]

        ].set_index("AI Model")

        st.bar_chart(
            monthly_cost_df,
            use_container_width=True
        )


        # GRAPH 3: INPUT VS OUTPUT COST

        st.subheader("3. Input cost vs output cost")

        input_output_df = results_df[

            [
                "AI Model",
                "Input Cost ($)",
                "Output Cost ($)"
            ]

        ].set_index("AI Model")

        st.bar_chart(
            input_output_df,
            use_container_width=True
        )


        # ------------------------------------------
        # CSV DOWNLOAD
        # ------------------------------------------

        st.divider()

        st.header("Download results")

        csv = results_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="Download cost comparison as CSV",
            data=csv,
            file_name="tokenscope_cost_comparison.csv",
            mime="text/csv",
            use_container_width=True
        )


        # ------------------------------------------
        # CALCULATION EXPLANATION
        # ------------------------------------------

        st.divider()

        with st.expander("How are these results calculated?"):

            st.markdown(
                """
                **1. Input token prediction**

                The trained Histogram Gradient Boosting model
                predicts the number of input tokens from the
                customer's text.

                **2. Estimated AI response tokens**

                Since this application does not generate an
                actual AI response, response tokens are estimated
                using the selected response length.

                | Response length | Estimation |
                |---|---:|
                | Short | 0.5 × input tokens |
                | Medium | 1 × input tokens |
                | Long | 2 × input tokens |

                **3. Monthly token usage**

                Monthly token usage = Tokens per request ×
                Monthly requests.

                **4. Input cost**

                Input cost = (Monthly input tokens ÷ 1,000,000)
                × Input price.

                **5. Output cost**

                Output cost = (Monthly response tokens ÷ 1,000,000)
                × Output price.

                **6. Total monthly cost**

                Monthly cost = Input cost + Output cost.

                **7. Yearly cost**

                Yearly cost = Monthly cost × 12.
                """
            )


        # ------------------------------------------
        # LIMITATIONS
        # ------------------------------------------

        with st.expander("Important information and limitations"):

            st.markdown(
                """
                - Input tokens are predicted using the trained
                  machine learning model.
                - Estimated AI response tokens are calculated
                  using the selected response length.
                - Response tokens are estimates, not actual
                  AI-generated output tokens.
                - This application does not generate AI answers
                  or connect to AI provider APIs.
                - No API keys are required.
                - Actual token usage can vary depending on the
                  AI model, prompt, response and tokenizer.
                - API costs are estimates based on the prices
                  entered in this application's pricing database.
                - Check the providers' official pricing pages
                  before making budget decisions.
                """
            )


        # ------------------------------------------
        # OFFICIAL PRICING SOURCES
        # ------------------------------------------

        st.divider()

        st.subheader("Official AI provider pricing pages")

        st.markdown(
            """
            - [OpenAI Pricing](https://openai.com/api/pricing/)
            - [Anthropic Pricing](https://www.anthropic.com/pricing)
            - [Google AI Pricing](https://ai.google.dev/gemini-api/docs/pricing)
            - [DeepSeek Pricing](https://api-docs.deepseek.com/quick_start/pricing)
            - [xAI Pricing](https://docs.x.ai/docs/models)
            """
        )