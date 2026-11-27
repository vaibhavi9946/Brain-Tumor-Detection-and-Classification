from pymongo import MongoClient
from datetime import datetime
from dotenv import load_dotenv
import os


load_dotenv()

mongo_uri = os.getenv("MONGODB_URI")


client = MongoClient(mongo_uri)


db = client["Brain_Tumor_DB"]


prediction_collection = db["predictions"]



def save_prediction(data):

    data["timestamp"] = datetime.utcnow()

    prediction_collection.insert_one(data)