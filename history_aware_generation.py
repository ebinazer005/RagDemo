from langchain_chroma import Chroma
from langchain_core.messages import SystemMessage , HumanMessage ,AIMessage
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from dotenv import load_dotenv

load_dotenv()


persist_directory= "db/chroma_db"

embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

db = Chroma(
    persist_directory= persist_directory,
    embedding_function= embedding_model
)

model = ChatGroq(model="llama-3.1-8b-instant")

chat_history = []


def ask_questions(user_qustions):

    if chat_history:
        message = [
            SystemMessage(content="Given the chat history, rewrite the new question to be standalone and searchable. Just return the rewritten question."),
            ]+chat_history +[
                    HumanMessage(content=f"new questions : {user_qustions}")  
            ]
        
        result = model.invoke(message) #send the message to groq model and get the response 
        search_question=result.content.strip() #----------->extract the content from the response 
        print(f"user_questions : {search_question}")
    else:
        search_question = user_qustions


        #retrive from the db 

    retrive = db.as_retriever(search_kwargs = {"k" : 3})
    doc = retrive.invoke(search_question)


    # Step 3: Create final prompt
    combined_input = f"""Based on the following documents, please answer this question: {user_qustions}

    Documents:
    {chr(10).join([f"- {doc.page_content}" for doc in doc])}

    Please provide a clear, helpful answer using only the information from these documents. If you can't find the answer in the documents, say "I don't have enough information to answer that question based on the provided documents."
    """

    #retrive the data

    message = [
        SystemMessage(content="You are a helpful assistant that answers questions based on provided documents and conversation history.")
    ]+chat_history+[
        HumanMessage(content=combined_input)
    ]

    result = model.invoke(message)
    answer = result.content

    #inseart the auns and questions for maintain the history 

    chat_history.append(HumanMessage(content=user_qustions))
    chat_history.append(AIMessage(content=answer))

    print(f"answer : {answer}")
    return answer

def start_chat():

    while True:
        qustion = input("\nYour question: ")

        if qustion == "quit":
            print("thankyou")
            break

        ask_questions(qustion)

    def main():
        start_chat()

    main()

if __name__ == "__main__":
    start_chat()
