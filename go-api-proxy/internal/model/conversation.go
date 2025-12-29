package model

import (
	"time"
)

// Conversation represents a chat session
type Conversation struct {
	ID        string    `gorm:"primaryKey;column:id"`
	DialogID  string    `gorm:"column:dialog_id"`
	UserID    string    `gorm:"column:user_id"`
	Name      string    `gorm:"column:name"`
	Message   string    `gorm:"column:message"`   // JSON array string
	Reference string    `gorm:"column:reference"` // JSON array string
	Source    string    `gorm:"column:source"`
	CreateTime time.Time `gorm:"column:create_time;autoCreateTime"`
	UpdateTime time.Time `gorm:"column:update_time;autoUpdateTime"`
}

func (Conversation) TableName() string {
	return "conversation"
}

// Message represents a single message in a conversation
type Message struct {
	Role      string  `json:"role"`
	Content   string  `json:"content"`
	ID        string  `json:"id,omitempty"`
	CreatedAt float64 `json:"created_at,omitempty"`
}

// Reference represents retrieval reference data
type Reference struct {
	Chunks   []Chunk   `json:"chunks"`
	DocAggs  []DocAgg  `json:"doc_aggs"`
	Total    int       `json:"total"`
}

// Chunk represents a retrieved document chunk
type Chunk struct {
	ChunkID           string    `json:"chunk_id,omitempty"`
	ID                string    `json:"id,omitempty"`
	Content           string    `json:"content,omitempty"`
	ContentWithWeight string    `json:"content_with_weight,omitempty"`
	ContentLtks       string    `json:"content_ltks,omitempty"`
	DocID             string    `json:"doc_id,omitempty"`
	DocumentID        string    `json:"document_id,omitempty"`
	DocnmKwd          string    `json:"docnm_kwd,omitempty"`
	DocumentName      string    `json:"document_name,omitempty"`
	KbID              string    `json:"kb_id,omitempty"`
	DatasetID         string    `json:"dataset_id,omitempty"`
	ImageID           string    `json:"image_id,omitempty"`
	ImgID             string    `json:"img_id,omitempty"`
	Similarity        float64   `json:"similarity,omitempty"`
	VectorSimilarity  float64   `json:"vector_similarity,omitempty"`
	TermSimilarity    float64   `json:"term_similarity,omitempty"`
	Vector            []float64 `json:"vector,omitempty"`
	Positions         []int     `json:"positions,omitempty"`
	ImportantKwd      []string  `json:"important_kwd,omitempty"`
	DocTypeKwd        string    `json:"doc_type_kwd,omitempty"`
	Highlight         string    `json:"highlight,omitempty"`
	URL               string    `json:"url,omitempty"`
}

// DocAgg represents document aggregation data
type DocAgg struct {
	DocName string `json:"doc_name"`
	DocID   string `json:"doc_id"`
	Count   int    `json:"count"`
}

// PromptConfig represents dialog prompt configuration
type PromptConfig struct {
	System       string           `json:"system"`
	Prologue     string           `json:"prologue"`
	Parameters   []PromptParam    `json:"parameters"`
	Quote        bool             `json:"quote"`
	EmptyResponse string          `json:"empty_response,omitempty"`
	Keyword      bool             `json:"keyword,omitempty"`
	CrossLanguages []string       `json:"cross_languages,omitempty"`
	TocEnhance   bool             `json:"toc_enhance,omitempty"`
	RefineMultiturn bool          `json:"refine_multiturn,omitempty"`
}

// PromptParam represents a prompt parameter
type PromptParam struct {
	Key      string `json:"key"`
	Optional bool   `json:"optional"`
}

// LLMSetting represents LLM configuration settings
type LLMSetting struct {
	Temperature  float64 `json:"temperature,omitempty"`
	TopP         float64 `json:"top_p,omitempty"`
	MaxTokens    int     `json:"max_tokens,omitempty"`
	PresencePenalty  float64 `json:"presence_penalty,omitempty"`
	FrequencyPenalty float64 `json:"frequency_penalty,omitempty"`
}
