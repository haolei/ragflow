package model



type TenantLLM struct {
	TenantID   string `gorm:"primaryKey;column:tenant_id"`
	LLMFactory string `gorm:"primaryKey;column:llm_factory"`
	LLMName    string `gorm:"primaryKey;column:llm_name"`
	ModelType  string `gorm:"column:model_type"`
	ApiKey     string `gorm:"column:api_key"`
	ApiBase    string `gorm:"column:api_base"`
	MaxTokens  int    `gorm:"column:max_tokens"`
	UsedTokens int    `gorm:"column:used_tokens"`
	Status     string `gorm:"column:status"`
}

func (TenantLLM) TableName() string {
	return "tenant_llm"
}

type Knowledgebase struct {
	ID                     string  `gorm:"primaryKey;column:id"`
	TenantID               string  `gorm:"column:tenant_id"`
	Name                   string  `gorm:"column:name"`
	Language               string  `gorm:"column:language"`
	Description            string  `gorm:"column:description"`
	EmbdID                 string  `gorm:"column:embd_id"`
	Permission             string  `gorm:"column:permission"`
	CreatedBy              string  `gorm:"column:created_by"`
	DocNum                 int     `gorm:"column:doc_num"`
	TokenNum               int     `gorm:"column:token_num"`
	ChunkNum               int     `gorm:"column:chunk_num"`
	SimilarityThreshold    float64 `gorm:"column:similarity_threshold"`
	VectorSimilarityWeight float64 `gorm:"column:vector_similarity_weight"`
	ParserID               string  `gorm:"column:parser_id"`
	ParserConfig           string  `gorm:"column:parser_config"` // JSON string
	Status                 string  `gorm:"column:status"`
}

func (Knowledgebase) TableName() string {
	return "knowledgebase"
}

type Dialog struct {
	ID                     string  `gorm:"primaryKey;column:id"`
	TenantID               string  `gorm:"column:tenant_id"`
	Name                   string  `gorm:"column:name"`
	Description            string  `gorm:"column:description"`
	Icon                   string  `gorm:"column:icon"`
	Language               string  `gorm:"column:language"`
	LLMID                  string  `gorm:"column:llm_id"`
	LLMSetting             string  `gorm:"column:llm_setting"` // JSON string
	PromptType             string  `gorm:"column:prompt_type"`
	PromptConfig           string  `gorm:"column:prompt_config"` // JSON string
	SimilarityThreshold    float64 `gorm:"column:similarity_threshold"`
	VectorSimilarityWeight float64 `gorm:"column:vector_similarity_weight"`
	TopN                   int     `gorm:"column:top_n"`
	TopK                   int     `gorm:"column:top_k"`
	DoRefer                string  `gorm:"column:do_refer"`
	RerankID               string  `gorm:"column:rerank_id"`
	KbIDs                  string  `gorm:"column:kb_ids"` // JSON list string
	Status                 string  `gorm:"column:status"`
	CreateTime             int64   `gorm:"column:create_time"`
	UpdateTime             int64   `gorm:"column:update_time"`
}

func (Dialog) TableName() string {
	return "dialog"
}

type User struct {
    ID string `gorm:"primaryKey;column:id"`
    Nickname string `gorm:"column:nickname"`
    Email string `gorm:"column:email"`
}

func (User) TableName() string {
    return "user"
}


type Document struct {
    ID string `gorm:"primaryKey;column:id"`
    KbID string `gorm:"column:kb_id"`
    Name string `gorm:"column:name"`
    Type string `gorm:"column:type"`
    Size int `gorm:"column:size"`
    TokenNum int `gorm:"column:token_num"`
    ChunkNum int `gorm:"column:chunk_num"`
    Progress float64 `gorm:"column:progress"`
    Run string `gorm:"column:run"`
    Status string `gorm:"column:status"`
    MetaFields string `gorm:"column:meta_fields"` // JSON string
}

func (Document) TableName() string {
    return "document"
}

// Search matches Python Search model from api/db/db_models.py
type Search struct {
    ID           string `gorm:"primaryKey;column:id"`
    Avatar       string `gorm:"column:avatar"`
    TenantID     string `gorm:"column:tenant_id"`
    Name         string `gorm:"column:name"`
    Description  string `gorm:"column:description"`
    CreatedBy    string `gorm:"column:created_by"`
    SearchConfig string `gorm:"column:search_config"` // JSON string
    Status       string `gorm:"column:status"`
    CreateTime   int64  `gorm:"column:create_time"`
    UpdateTime   int64  `gorm:"column:update_time"`
}

func (Search) TableName() string {
    return "search"
}

// UserTenant matches Python UserTenant model for permission checks
type UserTenant struct {
    ID       string `gorm:"primaryKey;column:id"`
    UserID   string `gorm:"column:user_id"`
    TenantID string `gorm:"column:tenant_id"`
    Role     string `gorm:"column:role"`
    Status   string `gorm:"column:status"`
}

func (UserTenant) TableName() string {
    return "user_tenant"
}

// APIToken matches Python APIToken model from api/db/db_models.py
// Used for authenticating API requests
type APIToken struct {
    TenantID string `gorm:"primaryKey;column:tenant_id"`
    Token    string `gorm:"primaryKey;column:token"`
    Beta     string `gorm:"column:beta"`  // The actual API key used in Authorization header
    DialogID string `gorm:"column:dialog_id"`
    Source   string `gorm:"column:source"`
    Status   string `gorm:"column:status"`
}

func (APIToken) TableName() string {
    return "api_token"
}
