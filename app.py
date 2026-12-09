import time
import streamlit as st
from ask import ask, collection, model

st.set_page_config(page_title="HR Policy Assistant", page_icon="📄")
st.title("📄 HR Policy Assistant")
st.caption("Answers come only from the Nexora HR policy PDF. Runs offline with Ollama.")

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("Settings")
    k = st.slider("Chunks to retrieve (top-k)", 1, 6, 4)
    st.markdown("**Try these:**")
    examples = [
        "How many casual leaves do I get per year?",
        "My father passed away. How many days of leave do I get?",
        "What is the notice period after confirmation?",
        "How much hotel limit do I get in metro cities?",
        "Who is the CEO of Nexora?",
    ]
    for e in examples:
        if st.button(e):
            st.session_state.pending = e
    if st.button("Clear chat"):
        st.session_state.messages = []

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("caption"):
            st.caption(m["caption"])

typed = st.chat_input("Ask about leave, notice period, expenses...")
question = typed or st.session_state.pop("pending", None)

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching the policy..."):
            start = time.time()
            answer, sources = ask(question, k=k)
            secs = time.time() - start
        st.markdown(answer)
        caption = "Sources: " + ", ".join(sources) + f"  |  {secs:.1f} sec"
        st.caption(caption)

        emb = model.encode([question]).tolist()
        res = collection.query(query_embeddings=emb, n_results=k)
        with st.expander("Retrieved chunks"):
            for d, meta in zip(res["documents"][0], res["metadatas"][0]):
                st.markdown(f"**Page {meta['page']}**")
                st.write(d)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "caption": caption}
    )