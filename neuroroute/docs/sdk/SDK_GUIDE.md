# NeuroRoute SDK Guide

## Python SDK (`sdks/python/`)

```python
from neuroroute import NeuroRoute

client = NeuroRoute(api_key="nr_live_...", base_url="http://localhost:8000")
response = client.generate(prompt="Explain transformer architecture")
print(response.output)
print(response.model, response.usage)
```

## TypeScript SDK (`sdks/typescript/`)

```typescript
import { NeuroRoute } from "@neuroroute/sdk";

const client = new NeuroRoute({
  apiKey: process.env.NEUROROUTE_API_KEY!,
  baseUrl: "http://localhost:8000",
});

const response = await client.generate({
  prompt: "Explain transformer architecture",
});
console.log(response.output);
```
