import streamlit as st
import time
import numpy as np

# Page configuration layout properties
st.set_page_config(page_title="AI Agent: Content Analysis Platform", page_icon="🤖", layout="wide")

st.title("🤖 AI Agent: Content Analysis Platform")
st.markdown("Automated Topic Categorization, Vector Duplicate Checking, Sentiment Polarity Mapping, & Fact Verification Architecture.")
st.hr()

# Sidebar Control Parameters
st.sidebar.header("🎛️ Agent Control Settings")
dup_threshold = st.sidebar.slider("Vector Duplication Threshold", min_value=0.50, max_value=1.00, value=0.85, step=0.05)
fact_keyword = st.sidebar.text_input("Wikipedia Fact-Check Entity Keyword", placeholder="e.g., Data privacy")

st.subheader("📝 Input Article Feed Workspace")
user_article_input = st.textarea("Paste your raw article or news statement text lines below:", height=200, 
                                placeholder="Type or paste text content here...")

if st.button("🚀 Trigger Full LangChain Content Audit", type="primary"):
    if not user_article_input.strip():
        st.warning("⚠️ Please provide a valid text sequence before execution.")
    else:
        with st.spinner("🦜 LangChain LCEL Graph Orchestrator invoking underlying neural models..."):
            start_time = time.time()

            # 1. Structure the dictionary payload context
            payload = {
                "text": user_article_input,
                "keyword": fact_keyword,
                "threshold": dup_threshold
            }

            try:
                # 2. Call the active pipeline global variable from your session environment
                # In order to read the runtime notebook scope, we tap the global framework components
                from __main__ import langchain_analysis_chain
                chain_outputs = langchain_analysis_chain.invoke(payload)
                duration = time.time() - start_time

                # Unpack response variables safely matching Stage 6 protocols
                is_dup, dup_score, dup_context = chain_outputs["duplication"]
                bias_metric, fact_metric = chain_outputs["editorial"]
                raw_topic = chain_outputs['topic']

                # Format string text wrappers
                topic_string = raw_topic if isinstance(raw_topic, str) else raw_topic
                clean_tone = bias_metric.replace("Biased", "High Sentiment Polarity")

                # Display Metrics Dashboard Layout Boxes
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric(label="📁 Predicted Topic Category", value=str(topic_string).upper())
                with col2:
                    st.metric(label="⏱️ Audit Execution Latency", value=f"{duration:.2f} Sec")
                with col3:
                    st.metric(label="🔒 Vector Database Match Score", value=f"{dup_score:.4f}")

                st.hr()

                # Columns for core analytical layouts
                left_panel, right_panel = st.columns(2)

                with left_panel:
                    st.subheader("🛡️ Integrity & Security Metrics")
                    if is_dup:
                        st.error(f"🚨 DUPLICATE DETECTED\n\nMatched content inside database index:\n\n\"{dup_context[:250]}...\"")
                    else:
                        st.success("✅ Unique Content Document: No duplicate vector history found inside the storage system.")

                    st.info(f"⚖️ **Text Tone Analysis:** {clean_tone}")
                    st.warning(f"🔍 **Fact Verification:** {fact_metric}")

                with right_panel:
                    st.subheader("📝 Generative Summarization Engine Output")
                    st.markdown(f'🚀 *Generated Summary via BART-Large CNN:*\n\n> "{chain_outputs["summary"]}"')

            except Exception as error_msg:
                st.error(f"❌ Notebook Runtime Mapping Error: {error_msg}")
                st.info("💡 Note: Please ensure that Cell 6 has been completely executed in this notebook session to instantiate the langchain_analysis_chain pipeline object.")
