from __future__ import annotations

import json
from pathlib import Path

import pytest

from asr_supervisor.docker import build_create_payload
from asr_supervisor.worker_spec import (
    OFFLINE_ENVIRONMENT,
    build_worker_container_spec,
    worker_id_for,
)
from tests.supervisor_support import fake_model_spec, write_supervisor_files


def test_worker_container_spec_passes_manifest_settings_and_read_only_mounts(
    tmp_path: Path,
) -> None:
    model = fake_model_spec(
        tmp_path,
        "fake-echo",
        gpu_ids=[1, 3],
        gpu_memory_utilization=0.37,
        tensor_parallel_size=2,
        adapter_options={"batch_size": 4, "max_new_tokens_per_second": 8.5},
    )
    files = write_supervisor_files(tmp_path, models=[model], stack_id="stack-a")
    config = files.load()
    model_entry = config.manifest.models[0]
    image = config.settings.image_for_adapter(model_entry.adapter)
    assert image is not None

    spec = build_worker_container_spec(
        model_entry,
        image=image,
        stack_id=config.settings.docker.stack_id,
        network=config.settings.docker.network,
        state_directory=config.state_directory,
        worker_port=config.settings.docker.worker_port,
        worker_host=config.settings.docker.worker_host,
        internal_token=config.internal_token,
    )

    assert spec.name == "asr-stack-a-fake-echo"
    assert spec.image == "asr/worker-fake:0.1.0"
    assert spec.labels == {
        "asr.managed": "true",
        "asr.stack": "stack-a",
        "asr.model-id": "fake-echo",
        "asr.worker-id": "asr-stack-a-fake-echo",
        "asr.adapter": "fake",
        "asr.runtime": "fake",
    }
    assert spec.network == "asr_internal"
    assert spec.port == 9002
    assert spec.host == "127.0.0.1"
    for key, value in OFFLINE_ENVIRONMENT.items():
        assert spec.env[key] == value
    assert spec.env["NVIDIA_DRIVER_CAPABILITIES"] == "compute,utility"
    assert spec.env["NVIDIA_VISIBLE_DEVICES"] == "1,3"
    assert spec.env["ASR_WORKER_MODEL_ID"] == "fake-echo"
    assert spec.env["ASR_WORKER_MODEL_PATH"] == str(files.model_paths["fake-echo"])
    assert spec.env["ASR_WORKER_ADAPTER"] == "fake"
    assert spec.env["ASR_WORKER_INTERNAL_TOKEN"] == "test-internal-token"
    assert spec.env["ASR_WORKER_GPU_ID"] == "1"
    assert spec.env["ASR_WORKER_GPU_IDS"] == "1,3"
    assert spec.env["ASR_WORKER_GPU_MEMORY_UTILIZATION"] == "0.37"
    assert spec.env["ASR_WORKER_TENSOR_PARALLEL_SIZE"] == "2"
    assert spec.env["ASR_WORKER_ADAPTER_OPTIONS"] == json.dumps(
        {"batch_size": 4, "max_new_tokens_per_second": 8.5},
        sort_keys=True,
        separators=(",", ":"),
    )
    assert spec.env["ASR_WORKER_BATCH_SIZE"] == "4"
    assert spec.env["ASR_WORKER_CHUNK_MAX_SECONDS"] == "30.0"
    assert spec.env["ASR_WORKER_HOST"] == "127.0.0.1"
    assert spec.env["ASR_WORKER_PORT"] == "9002"
    assert spec.env["ASR_WORKER_ID"] == "asr-stack-a-fake-echo"

    assert len(spec.mounts) == 2
    assert spec.mounts[0].source == str(files.model_paths["fake-echo"])
    assert spec.mounts[0].target == str(files.model_paths["fake-echo"])
    assert spec.mounts[0].read_only is True
    assert spec.mounts[1].source == str(files.state)
    assert spec.mounts[1].target == str(files.state)
    assert spec.mounts[1].read_only is True

    assert len(spec.device_requests) == 1
    device_request = spec.device_requests[0]
    assert device_request.driver == "nvidia"
    assert device_request.device_ids == ("1", "3")
    assert device_request.capabilities == (("gpu",),)


def test_docker_create_payload_renders_read_only_binds_and_declared_gpus(
    tmp_path: Path,
) -> None:
    model = fake_model_spec(
        tmp_path,
        "fake-echo",
        gpu_ids=[2],
        gpu_memory_utilization=0.5,
        adapter_options={"batch_size": 2},
    )
    files = write_supervisor_files(tmp_path, models=[model], stack_id="stack-a")
    config = files.load()
    model_entry = config.manifest.models[0]

    spec = build_worker_container_spec(
        model_entry,
        image="asr/worker-fake:0.1.0",
        stack_id=config.settings.docker.stack_id,
        network=config.settings.docker.network,
        state_directory=config.state_directory,
        worker_port=config.settings.docker.worker_port,
        worker_host=config.settings.docker.worker_host,
        internal_token=config.internal_token,
    )
    payload = build_create_payload(spec)

    assert payload["Image"] == "asr/worker-fake:0.1.0"
    assert payload["Labels"] == dict(spec.labels)
    assert payload["ExposedPorts"] == {"9002/tcp": {}}
    env = payload["Env"]
    assert isinstance(env, list)
    assert "ASR_WORKER_INTERNAL_TOKEN=test-internal-token" in env
    host_config = payload["HostConfig"]
    assert isinstance(host_config, dict)
    bind = f"{files.model_paths['fake-echo']}:{files.model_paths['fake-echo']}:ro"
    assert bind in host_config["Binds"]
    state_bind = f"{files.state}:{files.state}:ro"
    assert state_bind in host_config["Binds"]
    assert all(binding.endswith(":ro") for binding in host_config["Binds"])
    assert host_config["NetworkMode"] == "asr_internal"
    assert host_config["RestartPolicy"] == {"Name": "no"}
    assert host_config["AutoRemove"] is False
    assert "PortBindings" not in host_config
    assert "PublishAllPorts" not in host_config
    assert host_config["DeviceRequests"] == [
        {
            "Driver": "nvidia",
            "Count": 1,
            "DeviceIDs": ["2"],
            "Capabilities": [["gpu"]],
        }
    ]
    networking = payload["NetworkingConfig"]
    assert isinstance(networking, dict)
    endpoints = networking["EndpointsConfig"]
    assert endpoints == {"asr_internal": {"Aliases": ["asr-stack-a-fake-echo"]}}


def test_worker_id_is_container_name_safe() -> None:
    assert worker_id_for("My Stack", "Model/One") == "asr-my-stack-model-one"


def test_disabled_models_cannot_be_built_into_worker_specs(tmp_path: Path) -> None:
    model = fake_model_spec(tmp_path, "disabled", enabled=False)

    files = write_supervisor_files(tmp_path, models=[model])
    config = files.load()
    entry = config.manifest.models[0]

    with pytest.raises(ValueError, match="not enabled"):
        build_worker_container_spec(
            entry,
            image="asr/worker-fake:0.1.0",
            stack_id="stack",
            network="asr_internal",
            state_directory=tmp_path,
            worker_port=9002,
            worker_host="0.0.0.0",
            internal_token="token",
        )
