package service

import (
	"go-api-proxy/internal/model"
	"go-api-proxy/internal/storage"
	"time"
)

// Auth-related TTL caches (15 minutes)
var (
	kbAccessCache   = storage.NewTTLCache[bool](15 * time.Minute)
	apiTokenCache   = storage.NewTTLCache[string](15 * time.Minute)
)

// IsKBAccessibleByUser checks if a user has access to a knowledge base
// Matches Python KnowledgebaseService.accessible:
//   docs = cls.model.select(cls.model.id)
//       .join(UserTenant, on=(UserTenant.tenant_id == Knowledgebase.tenant_id))
//       .where(cls.model.id == kb_id, UserTenant.user_id == user_id)
func IsKBAccessibleByUser(kbID, userID string) bool {
	cacheKey := "user:" + kbID + ":" + userID
	if cached, ok := kbAccessCache.Get(cacheKey); ok {
		return cached
	}

	var count int64
	err := storage.DB.Table("knowledgebase").
		Joins("JOIN user_tenant ON user_tenant.tenant_id = knowledgebase.tenant_id").
		Where("knowledgebase.id = ? AND user_tenant.user_id = ?", kbID, userID).
		Count(&count).Error
	if err != nil {
		return false
	}
	result := count > 0
	kbAccessCache.Set(cacheKey, result)
	return result
}

// IsKBAccessibleByTenant checks if a knowledge base belongs to a tenant
// Used when we have tenant_id from API token instead of user_id
func IsKBAccessibleByTenant(kbID, tenantID string) bool {
	cacheKey := "tenant:" + kbID + ":" + tenantID
	if cached, ok := kbAccessCache.Get(cacheKey); ok {
		return cached
	}

	var count int64
	err := storage.DB.Table("knowledgebase").
		Where("id = ? AND tenant_id = ?", kbID, tenantID).
		Count(&count).Error
	if err != nil {
		return false
	}
	result := count > 0
	kbAccessCache.Set(cacheKey, result)
	return result
}

// GetTenantIDFromAPIToken retrieves the tenant_id associated with an API token
func GetTenantIDFromAPIToken(token string) (string, error) {
	if cached, ok := apiTokenCache.Get(token); ok {
		return cached, nil
	}

	var apiToken model.APIToken
	err := storage.DB.Where("token = ?", token).First(&apiToken).Error
	if err != nil {
		return "", err
	}
	apiTokenCache.Set(token, apiToken.TenantID)
	return apiToken.TenantID, nil
}

// ListDocumentsByKBs returns all document IDs that belong to the given knowledge bases
// Matches Python KnowledgebaseService.list_documents_by_ids:
//   doc_ids = cls.model.select(Document.id.alias("document_id"))
//       .join(Document, on=(cls.model.id == Document.kb_id))
//       .where(cls.model.id.in_(kb_ids))
func ListDocumentsByKBs(kbIDs []string) ([]string, error) {
	var docIDs []string
	err := storage.DB.Table("document").
		Select("document.id").
		Joins("JOIN knowledgebase ON knowledgebase.id = document.kb_id").
		Where("knowledgebase.id IN ?", kbIDs).
		Pluck("id", &docIDs).Error
	if err != nil {
		return nil, err
	}
	return docIDs, nil
}

// ValidateDocumentOwnership checks if all document_ids belong to the specified kb_ids
// Matches Python validation in /retrieval endpoint:
//   doc_ids_list = KnowledgebaseService.list_documents_by_ids(kb_ids)
//   for doc_id in doc_ids:
//       if doc_id not in doc_ids_list:
//           return get_error_data_result(f"The datasets don't own the document {doc_id}")
func ValidateDocumentOwnership(docIDs, kbIDs []string) (string, bool) {
	if len(docIDs) == 0 {
		return "", true
	}
	
	// Skip validation for metadata filter marker
	if len(docIDs) == 1 && docIDs[0] == "-999" {
		return "", true
	}
	
	validDocIDs, err := ListDocumentsByKBs(kbIDs)
	if err != nil {
		return "", false
	}
	
	validDocSet := make(map[string]bool)
	for _, id := range validDocIDs {
		validDocSet[id] = true
	}
	
	for _, docID := range docIDs {
		if !validDocSet[docID] {
			return docID, false
		}
	}
	
	return "", true
}
