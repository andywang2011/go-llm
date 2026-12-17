module github.com/andywang2011/go-llm/examples

go 1.27.5

require (
	github.com/andywang2011/go-llm v0.1.0
	github.com/andywang2011/go-llm/deepseek v0.1.0
	github.com/andywang2011/go-llm/gemini v0.1.0
	github.com/andywang2011/go-llm/openai v0.1.0
	github.com/andywang2011/go-llm/qwen v0.1.0
	github.com/openai/openai-go/v4 v4.12.0
	google.golang.org/genai v1.84.0
)

require (
	cloud.google.com/go v0.116.0 // indirect
	cloud.google.com/go/auth v0.9.3 // indirect
	cloud.google.com/go/compute/metadata v0.9.0 // indirect
	github.com/coder/websocket v1.8.15 // indirect
	github.com/golang/groupcache v0.0.0-20210331224755-41bb18bfe9da // indirect
	github.com/google/go-cmp v0.7.0 // indirect
	github.com/google/s2a-go v0.1.8 // indirect
	github.com/googleapis/enterprise-certificate-proxy v0.3.4 // indirect
	github.com/gorilla/websocket v1.5.3 // indirect
	github.com/tidwall/gjson v1.20.7 // indirect
	github.com/tidwall/match v1.1.1 // indirect
	github.com/tidwall/pretty v1.3.0 // indirect
	github.com/tidwall/sjson v1.2.7 // indirect
	go.opencensus.io v0.24.0 // indirect
	golang.org/x/crypto v0.60.0 // indirect
	golang.org/x/net v0.64.0 // indirect
	golang.org/x/sys v0.50.0 // indirect
	golang.org/x/text v0.44.0 // indirect
	google.golang.org/genproto/googleapis/rpc v0.0.0-20260414002931-afd174a4e478 // indirect
	google.golang.org/grpc v1.82.1 // indirect
	google.golang.org/protobuf v1.36.11 // indirect
)

// Build the examples against the library in this checkout. Delete these lines
// when copying an example into your own project.
replace (
	github.com/andywang2011/go-llm => ../
	github.com/andywang2011/go-llm/deepseek => ../deepseek
	github.com/andywang2011/go-llm/gemini => ../gemini
	github.com/andywang2011/go-llm/openai => ../openai
	github.com/andywang2011/go-llm/qwen => ../qwen
)
