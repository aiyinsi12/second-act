"""Query classifier: 0 maps to general knowledge, 1 to professional consultation."""
class QueryClassifier:
    def __init__(self, models):
        self.models = models

    def predict(self, query):
        return self.models.classify(query)
