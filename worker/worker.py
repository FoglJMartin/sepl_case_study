import os
import json
import redis
import pandas as pd

from ml.model import load_model, predict

redis_client = redis.Redis(
    host=os.getenv("REDIS_HOST", "localhost"),
    port=int(os.getenv("REDIS_PORT", 6379)),
    decode_responses=True,
    socket_timeout=None
)

randomforest_model = load_model()

def start_worker():
    print("Worker started. Waiting for tasks...")

    while True:
        
        task = redis_client.blpop("prediction_queue", timeout=0)

        task_id = task[1]

        print(f"Received task: {task_id}")

        passenger_data = redis_client.get(f"task:{task_id}")
        print("Received passenger data: ", passenger_data)
        passenger_dict = json.loads(passenger_data)
        print("Turned data into json loads: ", passenger_dict)
        #TODO - why the brackets?
        passenger_df = pd.DataFrame([passenger_dict])
        
        prediction = predict(model=randomforest_model, passenger_data=passenger_df)
        
        #TODO - int(prediction[0]) - not happy about
        redis_client.set(
            f"prediction:{task_id}", 
            json.dumps({"prediction": int(prediction[0])})
            )


if __name__ == "__main__":
    start_worker()