from langchain_text_splitters import RecursiveCharacterTextSplitter


def split_documents(documents,size=600,overlap=100):
    splitter = RecursiveCharacterTextSplitter(chunk_size=size,chunk_overlap=overlap,
        separators=['\n\n','\n','。','；','！','？','，',' ', ''],keep_separator=True)
    return [doc for doc in splitter.split_documents(documents) if doc.page_content.strip()]


def split_child_documents(documents,size=200,overlap=40):
    """Short vector passages retain their parent's source metadata."""
    return split_documents(documents,size,overlap)
