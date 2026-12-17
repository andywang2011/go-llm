package llm

import (
	"context"
	"net/http"
	"time"
)

// Image option enums. Vendors accept the values they support.
type (
	// ImageQuality is the quality level.
	ImageQuality string
	// ImageFormat is the output file format.
	ImageFormat string
	// ImageBackground is the background handling.
	ImageBackground string
	// ImageModeration is the moderation strictness.
	ImageModeration string
	// ImageStyle is the rendering style.
	ImageStyle string
	// InputFidelity is how closely an edit keeps the input.
	InputFidelity string
)

// Image option values.
const (
	ImageQualityAuto     ImageQuality = "auto"
	ImageQualityLow      ImageQuality = "low"
	ImageQualityMedium   ImageQuality = "medium"
	ImageQualityHigh     ImageQuality = "high"
	ImageQualityStandard ImageQuality = "standard"
	ImageQualityHD       ImageQuality = "hd"

	ImagePNG  ImageFormat = "png"
	ImageJPEG ImageFormat = "jpeg"
	ImageWebP ImageFormat = "webp"

	BackgroundAuto        ImageBackground = "auto"
	BackgroundTransparent ImageBackground = "transparent"
	BackgroundOpaque      ImageBackground = "opaque"

	ModerationAuto ImageModeration = "auto"
	ModerationLow  ImageModeration = "low"

	StyleVivid   ImageStyle = "vivid"
	StyleNatural ImageStyle = "natural"

	FidelityHigh InputFidelity = "high"
	FidelityLow  InputFidelity = "low"
)

// ImageReq generates images from Prompt, or edits Inputs when it is not empty.
type ImageReq struct {
	// Model is the image model or alias. Required.
	Model    string
	Provider string
	Prompt   string
	// NegativePrompt lists what to avoid, for vendors that take it.
	NegativePrompt string
	// N is the number of images; 0 means 1.
	N int
	// Size is the vendor's size string: "1024x1024" (OpenAI), "1024*1024"
	// (DashScope), "1K"/"2K" (Gemini). Empty is the vendor default.
	Size string
	// AspectRatio is "1:1", "16:9", ... for vendors that size by ratio.
	AspectRatio string
	// Quality is the vendor's quality level (ImageQuality constants).
	Quality ImageQuality
	// Format is the output format (ImageFormat constants).
	Format ImageFormat
	// Background is transparent, opaque or auto where supported
	// (OpenAI gpt-image; transparent needs png or webp).
	Background ImageBackground
	// Compression is the jpeg/webp compression level 1-100 where supported;
	// 0 leaves the default.
	Compression int
	// Moderation is the vendor's moderation level where supported.
	Moderation ImageModeration
	// Style is vivid or natural for models that take a style (dall-e-3).
	Style ImageStyle
	// InputFidelity is how closely an edit keeps the input's details (faces,
	// logos), where supported.
	InputFidelity InputFidelity
	// Inputs are reference or source images; non-empty means an edit.
	Inputs []ImageInput
	// Mask marks the region to edit (transparent pixels), where supported.
	Mask   *ImageInput
	Extra  map[string]any
	Header http.Header
}

// ImageInput is an input image given as bytes or as a URL.
type ImageInput struct {
	Data     []byte
	MIMEType string
	// Filename is sent with multipart uploads; a default is used when empty.
	Filename string
	URL      string
}

// Image is one generated image: bytes, a URL, or both.
type Image struct {
	Data     []byte
	MIMEType string
	// URL is set when the vendor returns a link; links usually expire, so
	// download and store the image promptly.
	URL string
	// RevisedPrompt is the prompt the vendor actually used, when it rewrites prompts.
	RevisedPrompt string
}

// ImageResp is the result of [Client.GenerateImage].
type ImageResp struct {
	Model    string
	Provider string
	Images   []Image
	// Text is any text the model returned alongside the images.
	Text  string
	Usage Usage
	Raw   []byte
}

// TaskStatus is the normalised status of an asynchronous task.
type TaskStatus string

// Task statuses.
const (
	TaskPending   TaskStatus = "pending"
	TaskRunning   TaskStatus = "running"
	TaskSucceeded TaskStatus = "succeeded"
	TaskFailed    TaskStatus = "failed"
	TaskCancelled TaskStatus = "cancelled"
	TaskUnknown   TaskStatus = "unknown"
)

// Done reports whether s is terminal.
func (s TaskStatus) Done() bool {
	return s == TaskSucceeded || s == TaskFailed || s == TaskCancelled || s == TaskUnknown
}

// TaskRef identifies an asynchronous task. Model routes the call, exactly as
// in the request that created it; store it with ID.
type TaskRef struct {
	Model    string
	Provider string
	ID       string
}

// ImageTask is the state of an asynchronous image task.
type ImageTask struct {
	ID        string
	Model     string
	Provider  string
	Status    TaskStatus
	RawStatus string
	// Images is set when Status is TaskSucceeded.
	Images []Image
	// Err is set when Status is TaskFailed.
	Err       *Error
	CreatedAt time.Time
	Raw       []byte
}

// Ref returns the reference used to poll t.
func (t *ImageTask) Ref() TaskRef { return TaskRef{Model: t.Model, Provider: t.Provider, ID: t.ID} }

func validateImage(req *ImageReq) error {
	if req.Model == "" && req.Provider == "" {
		return InvalidRequest("Model is required")
	}
	if req.Prompt == "" && len(req.Inputs) == 0 {
		return InvalidRequest("Prompt is required")
	}
	if req.N < 0 {
		return InvalidRequest("N must not be negative")
	}
	if req.Compression < 0 || req.Compression > 100 {
		return InvalidRequest("Compression must be 0-100")
	}
	for i, in := range req.Inputs {
		if len(in.Data) == 0 && in.URL == "" {
			return InvalidRequest("Inputs[%d] needs Data or URL", i)
		}
	}
	return nil
}

// EditImage implements [Client]: GenerateImage with at least one input image.
func (c *client) EditImage(ctx context.Context, req ImageReq) (*ImageResp, error) {
	if len(req.Inputs) == 0 {
		return nil, InvalidRequest("EditImage needs at least one input image")
	}
	return c.GenerateImage(ctx, req)
}

// GenerateImage implements [Client]. It retries only throttled calls, since
// a failed generation may still have been billed.
func (c *client) GenerateImage(ctx context.Context, req ImageReq) (*ImageResp, error) {
	if err := validateImage(&req); err != nil {
		return nil, err
	}
	return invoke(ctx, c, OpImage, req.Model, req.Provider, CapImage, retryThrottled,
		func(p Provider, model string) (*ImageResp, error) {
			r := req
			r.Model = model
			resp, err := p.(ImageProvider).GenerateImage(ctx, r)
			if err != nil {
				return nil, err
			}
			if resp.Provider == "" {
				resp.Provider = p.Name()
			}
			return resp, nil
		},
		func(r *ImageResp) Usage { return r.Usage })
}

// SubmitImage implements [Client].
func (c *client) SubmitImage(ctx context.Context, req ImageReq) (*ImageTask, error) {
	if err := validateImage(&req); err != nil {
		return nil, err
	}
	return invoke(ctx, c, OpImageSubmit, req.Model, req.Provider, CapImageTask, retryThrottled,
		func(p Provider, model string) (*ImageTask, error) {
			r := req
			r.Model = model
			t, err := p.(ImageTaskProvider).SubmitImage(ctx, r)
			if err != nil {
				return nil, err
			}
			fillTask(t, p.Name(), model)
			return t, nil
		}, nil)
}

// GetImageTask implements [Client].
func (c *client) GetImageTask(ctx context.Context, ref TaskRef) (*ImageTask, error) {
	if ref.ID == "" {
		return nil, InvalidRequest("task ID is required")
	}
	return invoke(ctx, c, OpImageTask, ref.Model, ref.Provider, CapImageTask, retryAll,
		func(p Provider, model string) (*ImageTask, error) {
			r := ref
			r.Model = model
			t, err := p.(ImageTaskProvider).GetImageTask(ctx, r)
			if err != nil {
				return nil, err
			}
			fillTask(t, p.Name(), model)
			return t, nil
		}, nil)
}

func fillTask(t *ImageTask, provider, model string) {
	if t.Provider == "" {
		t.Provider = provider
	}
	if t.Model == "" {
		t.Model = model
	}
}
