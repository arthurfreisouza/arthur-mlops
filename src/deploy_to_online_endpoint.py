from azure.identity import DefaultAzureCredential
from azure.ai.ml import MLClient
from azure.ai.ml.entities import (
    DataCollector,
    DeploymentCollection,
    ManagedOnlineDeployment,
    ManagedOnlineEndpoint,
    Model,
)
from azure.ai.ml.constants import AssetTypes
from azure.core.exceptions import ResourceNotFoundError

import argparse
import datetime
import os


def get_data_collector() -> DataCollector:
    return DataCollector(
        collections={
            "model_inputs": DeploymentCollection(enabled="true"),
            "model_outputs": DeploymentCollection(enabled="true"),
        }
    )


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--subscription-id", dest="subscription_id", required=True)
    parser.add_argument("--resource-group", dest="resource_group", required=True)
    parser.add_argument("--workspace", dest="workspace", required=True)
    parser.add_argument("--endpoint-name", dest="endpoint_name", default="diabetes-endpoint")
    parser.add_argument("--deployment-name", dest="deployment_name", default="blue")
    parser.add_argument("--job-name", dest="job_name", default=None,
                        help="Training job whose MLflow model to deploy (default: latest completed prod job)")

    return parser.parse_args()


def get_ml_client(subscription_id: str, resource_group: str, workspace: str) -> MLClient:
    credential = DefaultAzureCredential()
    return MLClient(
        credential=credential,
        subscription_id=subscription_id,
        resource_group_name=resource_group,
        workspace_name=workspace,
    )


def ensure_endpoint(ml_client: MLClient, endpoint_name: str) -> ManagedOnlineEndpoint:
    try:
        return ml_client.online_endpoints.get(name=endpoint_name)
    except ResourceNotFoundError:
        endpoint = ManagedOnlineEndpoint(
            name=endpoint_name,
            description="Online endpoint for MLflow diabetes model",
            auth_mode="key",
        )
        return ml_client.online_endpoints.begin_create_or_update(endpoint).result()


def find_latest_prod_job(ml_client: MLClient):
    # most recent completed prod training job (named diabetes-train-prod-<run id>)
    jobs = [
        j for j in ml_client.jobs.list()
        if (j.name or "").startswith("diabetes-train-prod-") and j.status == "Completed"
    ]
    if not jobs:
        return None
    jobs.sort(key=lambda j: j.creation_context.created_at, reverse=True)
    return jobs[0].name


def download_job_model(ml_client: MLClient, job_name: str) -> str:
    # download the job's artifacts and return the folder that contains the MLmodel file
    download_dir = os.path.join("downloaded-model", job_name)
    os.makedirs(download_dir, exist_ok=True)
    ml_client.jobs.download(name=job_name, download_path=download_dir, all=True)

    for root, _dirs, files in os.walk(download_dir):
        if "MLmodel" in files:
            print(f"Found MLflow model in: {root}")
            return root

    raise RuntimeError(
        f"No MLflow model (MLmodel file) found in outputs of job {job_name}. "
        "Check that the training script logs the model with mlflow.sklearn.log_model."
    )


def create_or_update_deployment(
    ml_client: MLClient,
    endpoint_name: str,
    deployment_name: str,
    job_name: str = None,
) -> ManagedOnlineDeployment:
    job_name = job_name or find_latest_prod_job(ml_client)
    if job_name:
        print(f"Deploying model trained by job: {job_name}")
        model_path = download_job_model(ml_client, job_name)
        model = Model(
            path=model_path,
            type=AssetTypes.MLFLOW_MODEL,
            description=f"MLflow diabetes model from job {job_name}",
        )
    else:
        print("No completed prod training job found; deploying the model in ./model")
        model = Model(
            path="./model",
            type=AssetTypes.MLFLOW_MODEL,
            description="MLflow diabetes classification model",
        )

    deployment = ManagedOnlineDeployment(
        name=deployment_name,
        endpoint_name=endpoint_name,
        model=model,
        instance_type="Standard_D2as_v4",
        instance_count=1,
        data_collector=get_data_collector(),
    )

    return ml_client.online_deployments.begin_create_or_update(deployment).result()


def set_traffic_to_deployment(ml_client: MLClient, endpoint_name: str, deployment_name: str) -> None:
    endpoint = ml_client.online_endpoints.get(name=endpoint_name)
    endpoint.traffic = {deployment_name: 100}
    ml_client.online_endpoints.begin_create_or_update(endpoint).result()


def main() -> None:
    args = parse_args()

    print("Connecting to Azure Machine Learning workspace...")
    ml_client = get_ml_client(
        subscription_id=args.subscription_id,
        resource_group=args.resource_group,
        workspace=args.workspace,
    )

    print(f"Ensuring online endpoint '{args.endpoint_name}' exists...")
    endpoint = ensure_endpoint(ml_client, args.endpoint_name)
    print(f"Using endpoint: {endpoint.name}")

    print(f"Creating or updating deployment '{args.deployment_name}'...")
    deployment = create_or_update_deployment(
        ml_client=ml_client,
        endpoint_name=endpoint.name,
        deployment_name=args.deployment_name,
        job_name=args.job_name,
    )
    print(f"Deployment state: {deployment.provisioning_state}")

    print("Directing 100% of traffic to the deployment...")
    set_traffic_to_deployment(ml_client, endpoint.name, args.deployment_name)

    endpoint = ml_client.online_endpoints.get(name=endpoint.name)
    print(f"Deployment complete. Scoring URI: {endpoint.scoring_uri}")


if __name__ == "__main__":
    main()
