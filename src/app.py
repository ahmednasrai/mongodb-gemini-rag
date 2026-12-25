import sys
from pathlib import Path

# Allow running via `streamlit run src/app.py` from project root
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import streamlit as st
from src.controllers.rag_controller import RAGController

st.set_page_config(
    page_title="نظام RAG مع MongoDB",
    page_icon="🤖",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container { direction: rtl; text-align: right; }
    .stChatMessage { direction: rtl; text-align: right; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_controller() -> RAGController:
    return RAGController()


try:
    rag = load_controller()
except Exception as exc:
    st.error(f"تعذّر تشغيل النظام: {exc}")
    st.info("تأكد من تشغيل MongoDB وضبط GEMINI_API_KEY و MONGODB_URI داخل ملف .env.")
    st.stop()

SESSION_ID = "streamlit_default"

with st.sidebar:
    st.header("📁 إدارة المستندات")
    uploaded_files = st.file_uploader(
        "ارفع ملفاتك (PDF / DOCX / TXT)",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
    )

    if st.button("فهرسة الملفات في MongoDB", use_container_width=True, type="primary"):
        if not uploaded_files:
            st.warning("اختر ملفًا واحدًا على الأقل.")
        else:
            with st.spinner("جارٍ استخراج النص وإنشاء الـ Embeddings..."):
                for file in uploaded_files:
                    try:
                        res = rag.upload_document(file.name, file.getvalue())
                        if res["status"] == "indexed":
                            st.success(res["message"])
                        else:
                            st.info(f"{file.name}: {res['message']}")
                    except Exception as err:
                        st.error(f"خطأ في {file.name}: {err}")

    st.divider()
    st.subheader("المستندات المفهرسة")
    docs = rag.list_documents()
    if not docs:
        st.caption("لا توجد ملفات مرفوعة حاليًا.")
    else:
        for doc in docs:
            col1, col2 = st.columns([4, 1])
            with col1:
                st.write(
                    f"**{doc['source']}**\n\n{doc['pages_count']} صفحة • {doc['chunks']} مقطع"
                )
            with col2:
                if st.button("🗑️", key=f"del_{doc['source']}", help="حذف المستند"):
                    rag.delete_document(doc["source"])
                    st.rerun()

    st.divider()
    if st.button("مسح سجل المحادثة", use_container_width=True):
        rag.clear_history(SESSION_ID)
        st.rerun()

st.title("🤖 مساعدك الذكي للمستندات (RAG + MongoDB)")
st.caption("اسأل أي سؤال بالعربية أو الإنجليزية، وستظهر الإجابة مع رقم الصفحة والمصدر.")

history = rag.get_history(SESSION_ID)
for msg in history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("sources"):
            with st.expander("عرض المصادر المسترجعة"):
                for src in msg["sources"]:
                    st.markdown(
                        f"**{src['source']}** (ص {src['page']}) — درجة التطابق: `{src['score']}`\n\n> {src['text']}"
                    )

if question := st.chat_input("اكتب سؤالك هنا..."):
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("جارٍ البحث في MongoDB وصياغة الإجابة..."):
            try:
                result = rag.ask_question(question, session_id=SESSION_ID)
                st.markdown(result["answer"])
                if result["sources"]:
                    with st.expander("عرض المصادر المسترجعة"):
                        for src in result["sources"]:
                            st.markdown(
                                f"**{src['source']}** (ص {src['page']}) — درجة التطابق: `{src['score']}`\n\n> {src['text']}"
                            )
            except Exception as err:
                st.error(f"حدث خطأ أثناء المعالجة: {err}")
