"""
Redis worker file
"""
import json
import os

import pandas as pd
import redis

from ml.model import load_model, predict

redis_client = redis.Redis(
    host=os.getenv("REDIS_HOST", "localhost"),
    port=int(os.getenv("REDIS_PORT", "6379")),
    decode_responses=True,
    socket_timeout=None
)

randomforest_model = load_model()

def start_worker():
    """
    Function for starting the Redis worker
    """
    print("Worker started. Waiting for tasks...")

    while True:
        #Tries to get the next task from the prediction_queue
        #blpop - function is blocking, waits indefinitely
        task = redis_client.blpop("prediction_queue", timeout=0)

        task_id = task[1]

        print(f"Received task: {task_id}")
        #Takes the passenger data using the key task:task_id
        passenger_data = redis_client.get(f"task:{task_id}")
        print("Received passenger data: ", passenger_data)
        #Loads the json
        passenger_dict = json.loads(passenger_data)
        print("Turned data into json loads: ", passenger_dict)
        #TODO - why the brackets?
        #Turns the json into Dataframe for further processing
        passenger_df = pd.DataFrame([passenger_dict])
        #Calls the predict function, to predict whether the passenger survives or not
        prediction = predict(model=randomforest_model, passenger_data=passenger_df)
        
        #The result of the prediction is written back into Redis
        redis_client.set(
            f"prediction:{task_id}", 
            json.dumps({"prediction": int(prediction[0])})
            )


if __name__ == "__main__":
    start_worker()