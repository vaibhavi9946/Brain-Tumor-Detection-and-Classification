import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from pymongo import MongoClient #to access the mongo database mongoclient is the library
from datetime import datetime
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware #to allow all apis of all devices to access the fastapi
from pydantic import BaseModel

load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")
mongo_uri = os.getenv("MONGODB_URI")

client = MongoClient(mongo_uri)
db = client["Project0"]
collection = db["users"]

#to access fast api
app = FastAPI()

class ChatRequest(BaseModel):
   user_id: str
   question: str
   prediction: str = ""
   accuracy: str = ""
   image_file: str = ""

#to allow all apis of all devices to access the fastapi,so it is added so that everyone can access our api
app.add_middleware(
   CORSMiddleware,
   allow_origins=["*"], # to allow all origins to access our fastapi
   allow_methods=["*"], # to allow all origins to access our fastapi
   allow_headers=["*"], # help us to add the headers
   allow_credentials=True,
)

prompt = ChatPromptTemplate.from_messages (
    [
       ("system",
   "You are an educational brain tumor assistant. "
   "Give simple, short, medically responsible answers about brain tumors, MRI result understanding, symptoms, precautions, and next steps. "
   "Use the uploaded MRI result context only if it is provided. "
   "Do not claim to replace a doctor. "
   "Do not give exact diagnosis, exact tumor size, exact tumor location, or emergency medical certainty unless explicitly supported by the provided result context. "
   "If prediction confidence is low or moderate, mention that the result should be clinically reviewed."
),
    ("system",
     "Current uploaded MRI result context:\n"
     "Predicted tumor type: {prediction}\n"
     "Confidence: {accuracy}\n"
     "Uploaded image file: {image_file}\n"
    ),
    ("placeholder", "{history}"),
    ("user", "{question}")
    ]
    )

llm = ChatGroq(api_key = groq_api_key, model= "openai/gpt-oss-20b")
chain = prompt | llm



def get_history(user_id):
    chats = collection.find({"user_id": user_id}).sort("timestamp", 1)
    history = []
    for chat in chats:
     history.append((chat ["role"], chat["message"]))
    return history

@app.get("/") #root route
def home():
  return {"message": "Welcome! I am a Brain Tumor Assistant Chatbot API."}

@app.post("/chat")
def chat(request: ChatRequest): 
    print("Current Chat User ID:", request.user_id)
    #to get history for this user:
    history = get_history(request.user_id)
    #to get the ai response:
    response = chain.invoke({
       
        "history": history,
        "question": request.question,
        "prediction": request.prediction,
        "accuracy": request.accuracy,
        "image_file": request.image_file
    })

    #save user question to Mongo DB
    collection.insert_one({
       "user_id": request.user_id,
       "role":"user",
       "message": request.question,
       "timestamp" : datetime.utcnow()
    })
 
 #save ai answer to mongodb
    collection.insert_one({
    "user_id":request.user_id ,
     "role":"assistant",
     "message":response.content, 
     "timestamp": datetime.utcnow()
     })
    # to print the ai response:
    return {"response": response.content}

@app.get("/history/{user_id}")
def get_chat_history(user_id: str):
    chats = collection.find({"user_id": user_id}).sort("timestamp", 1)

    messages = []

    for chat in chats:
        messages.append({
            "role": chat["role"],
            "message": chat["message"]
        })

    return {"messages": messages} 


