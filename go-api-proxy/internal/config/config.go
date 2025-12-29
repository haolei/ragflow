package config

import (
	"log"
	"os"
	"strconv"
)

type Config struct {
	ServerPort string

	// Database
	MySQLUser     string
	MySQLPassword string
	MySQLHost     string
	MySQLPort     string
	MySQLDb       string

	// Redis
	RedisHost     string
	RedisPort     string
	RedisPassword string
	RedisDb       int

	// ElasticSearch / Infinity
	ESUrl      string
	ESUsername string
	ESPassword string
}

func LoadConfig() *Config {
	return &Config{
		ServerPort: getEnv("SERVER_PORT", "8080"),

		MySQLUser:     getEnv("MYSQL_USER", "root"),
		MySQLPassword: getEnv("MYSQL_PASSWORD", "infini_rag_flow"),
		MySQLHost:     getEnv("MYSQL_HOST", "mysql"),
		MySQLPort:     getEnv("MYSQL_PORT", "3306"),
		MySQLDb:       getEnv("MYSQL_DBNAME", "rag_flow"),

		RedisHost:     getEnv("REDIS_HOST", "redis"),
		RedisPort:     getEnv("REDIS_PORT", "6379"),
		RedisPassword: getEnv("REDIS_PASSWORD", "infini_rag_flow"),
		RedisDb:       getEnvInt("REDIS_DB", 1),

		ESUrl:      getEnv("ES_URL", getEnv("ES_HOST", "http://es01:9200")),
		ESUsername: getEnv("ES_USERNAME", getEnv("ELASTIC_USERNAME", "elastic")),
		ESPassword: getEnv("ES_PASSWORD", getEnv("ELASTIC_PASSWORD", "infini_rag_flow")),
	}
}

func getEnv(key, defaultValue string) string {
	value, exists := os.LookupEnv(key)
	if !exists {
		return defaultValue
	}
	return value
}

func getEnvInt(key string, defaultValue int) int {
	valueStr, exists := os.LookupEnv(key)
	if !exists {
		return defaultValue
	}
	value, err := strconv.Atoi(valueStr)
	if err != nil {
		log.Printf("Invalid integer for %s: %s, using default %d", key, valueStr, defaultValue)
		return defaultValue
	}
	return value
}

func getEnvBool(key string, defaultValue bool) bool {
	valueStr, exists := os.LookupEnv(key)
	if !exists {
		return defaultValue
	}
	value, err := strconv.ParseBool(valueStr)
	if err != nil {
		log.Printf("Invalid boolean for %s: %s, using default %v", key, valueStr, defaultValue)
		return defaultValue
	}
	return value
}
