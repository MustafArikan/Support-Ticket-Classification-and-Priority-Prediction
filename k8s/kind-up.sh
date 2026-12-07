#!/usr/bin/env bash
# Bring up the API on a local kind cluster with HPA and the Kubernetes Dashboard.
# Needs: docker, kind, kubectl, and the API image built by `docker compose build api`.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CLUSTER=staj
IMAGE=support-ticket-api:latest
DASHBOARD_URL=https://raw.githubusercontent.com/kubernetes/dashboard/v2.7.0/aio/deploy/recommended.yaml
METRICS_URL=https://github.com/kubernetes-sigs/metrics-server/releases/latest/download/components.yaml

if ! kind get clusters | grep -qx "$CLUSTER"; then
  kind create cluster --name "$CLUSTER" --config - <<EOF
kind: Cluster
apiVersion: kind.x-k8s.io/v1alpha4
nodes:
- role: control-plane
  extraMounts:
  - hostPath: $ROOT/models
    containerPath: /models
    readOnly: true
  extraPortMappings:
  - containerPort: 30080   # support-ticket-api-service nodePort
    hostPort: 8090
EOF
fi
kubectl config use-context "kind-$CLUSTER" >/dev/null

docker image inspect staj-api >/dev/null
docker tag staj-api "$IMAGE"
kind load docker-image "$IMAGE" --name "$CLUSTER"

# HPA needs metrics-server; kind kubelets use self-signed certs.
kubectl apply -f "$METRICS_URL"
kubectl -n kube-system patch deployment metrics-server --type=json \
  -p '[{"op":"add","path":"/spec/template/spec/containers/0/args/-","value":"--kubelet-insecure-tls"}]' 2>/dev/null || true

kubectl apply -f "$ROOT/k8s/configmap.yaml" -f "$ROOT/k8s/deployment.yaml" \
  -f "$ROOT/k8s/service.yaml" -f "$ROOT/k8s/hpa.yaml"
# Picks up a rebuilt image that kept the same tag.
kubectl rollout restart deployment/support-ticket-api
kubectl rollout status deployment/support-ticket-api --timeout=600s

kubectl apply -f "$DASHBOARD_URL"
# Local demo cluster only: skip-login with read-only "view" access, no token pasting on stage.
kubectl -n kubernetes-dashboard patch deployment kubernetes-dashboard --type=json \
  -p '[{"op":"add","path":"/spec/template/spec/containers/0/args/-","value":"--enable-skip-login"}]' 2>/dev/null || true
kubectl create clusterrolebinding kubernetes-dashboard-view --clusterrole=view \
  --serviceaccount=kubernetes-dashboard:kubernetes-dashboard 2>/dev/null || true
kubectl -n kubernetes-dashboard rollout status deployment/kubernetes-dashboard --timeout=180s

pkill -f "kubectl proxy --port=8002" 2>/dev/null || true
nohup kubectl proxy --port=8002 >/dev/null 2>&1 &

curl -fsS --retry 10 --retry-delay 3 --retry-all-errors localhost:8090/health && echo
kubectl get pods,svc,hpa
echo "API (k8s):  http://localhost:8090/docs"
echo "Dashboard:  http://localhost:8002/api/v1/namespaces/kubernetes-dashboard/services/https:kubernetes-dashboard:/proxy/  (Skip)"
