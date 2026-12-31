"""S3-compatible raw document store (Neon Object Storage, R2, SeaweedFS, AWS S3)."""

from typing import Any, List

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

__all__ = ["S3DocumentStore", "create_s3_store_from_settings"]


class S3DocumentStore:
    def __init__(
        self,
        endpoint_url: str,
        bucket: str,
        access_key_id: str,
        secret_access_key: str,
        region: str = "us-east-1",
        force_path_style: bool = True,
    ) -> None:
        if not all([endpoint_url, bucket, access_key_id, secret_access_key]):
            raise ValueError(
                "S3_ENDPOINT_URL, S3_BUCKET, S3_ACCESS_KEY_ID, and "
                "S3_SECRET_ACCESS_KEY must all be set."
            )
        self.bucket = bucket
        self.endpoint_url = endpoint_url.rstrip("/")
        addressing = "path" if force_path_style else "virtual"
        self._client = boto3.client(
            "s3",
            endpoint_url=self.endpoint_url,
            aws_access_key_id=access_key_id,
            aws_secret_access_key=secret_access_key,
            region_name=region or "us-east-1",
            config=Config(
                signature_version="s3v4",
                s3={"addressing_style": addressing},
                request_checksum_calculation="when_required",
                response_checksum_validation="when_required",
            ),
        )

    @staticmethod
    def build_key(tenant_id: str, doc_id: str, filename: str) -> str:
        return "tenants/{0}/documents/{1}/{2}".format(tenant_id, doc_id, filename)

    def put_bytes(
        self,
        key: str,
        data: bytes,
        content_type: str = "application/octet-stream",
    ) -> str:
        self._client.put_object(
            Bucket=self.bucket,
            Key=key,
            Body=data,
            ContentType=content_type or "application/octet-stream",
        )
        return key

    def get_bytes(self, key: str) -> bytes:
        resp = self._client.get_object(Bucket=self.bucket, Key=key)
        return bytes(resp["Body"].read())

    def exists(self, key: str) -> bool:
        try:
            self._client.head_object(Bucket=self.bucket, Key=key)
            return True
        except ClientError as exc:
            code = str(exc.response.get("Error", {}).get("Code", ""))
            if code in ("404", "NoSuchKey", "NotFound"):
                return False
            raise

    def delete(self, key: str) -> None:
        self._client.delete_object(Bucket=self.bucket, Key=key)

    def list_keys(self, prefix: str = "") -> List[str]:
        keys: List[str] = []
        paginator = self._client.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=self.bucket, Prefix=prefix):
            for obj in page.get("Contents", []) or []:
                keys.append(str(obj["Key"]))
        return keys


def create_s3_store_from_settings(settings: Any) -> S3DocumentStore:
    return S3DocumentStore(
        endpoint_url=str(getattr(settings, "s3_endpoint_url", "") or ""),
        bucket=str(getattr(settings, "s3_bucket", "") or ""),
        access_key_id=str(getattr(settings, "s3_access_key_id", "") or ""),
        secret_access_key=str(getattr(settings, "s3_secret_access_key", "") or ""),
        region=str(getattr(settings, "s3_region", "us-east-1") or "us-east-1"),
        force_path_style=bool(getattr(settings, "s3_force_path_style", True)),
    )