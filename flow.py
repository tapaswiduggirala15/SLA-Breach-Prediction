from prefect import flow, task
import subprocess
import sys

@task
def generate_data():
    subprocess.run([sys.executable, "generate_data.py"], check=True)

@task
def train_evaluate():
    subprocess.run([sys.executable, "train.py"], check=True)

@flow(name="SLA Breach MLOps Pipeline")
def mlops_pipeline():
    generate_data()
    train_evaluate()

if __name__ == "__main__":
    mlops_pipeline()
