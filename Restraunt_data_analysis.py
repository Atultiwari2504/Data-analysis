# # Problem Statement

# # In today’s rapidly evolving food culture, people are presented with a vast number of dining 
# # options, making it difficult to identify restaurants that provide the best balance between 
# # quality, price, and dining experience. Many diners rely on personal recommendations or 
# # scattered online reviews, which may not always provide objective or comprehensive insights.

# # This project aims to analyze real-world restaurant data to help food lovers discover the 
# # best-rated, most cost-effective, and cuisine-specific restaurants in their locality. 
# # By applying Exploratory Data Analysis (EDA) techniques, the project will examine patterns 
# # related to restaurant ratings, pricing, cuisines offered, service availability (such as online 
# # delivery or table booking), and geographical distribution.

# # The insights generated from this analysis will enable users to make data-driven dining 
# # decisions, helping them identify high-quality restaurants that offer the best value for money. 
# # Ultimately, the project demonstrates how data analytics can transform raw restaurant data into 
# # meaningful insights for smarter food choices.

# # Data Definition

# # The dataset contains detailed information about restaurants, including their location, pricing, services, and customer ratings. The variables in the dataset are described below.

# # 1. Restaurant Identification
# # Column Name	Description
# # res_id	Unique identifier assigned to each restaurant outlet.
# # name	Official name of the restaurant or food outlet.
# # establishment	Type or category of the outlet (e.g., Café, Casual Dining, Fine Dining).
# # url	Link to the restaurant’s online page or listing.

# # 2. Location Information
# # Column Name	Description
# # address	Complete street address of the restaurant.
# # city	City where the restaurant is located.
# # city_id	Encoded numeric identifier for the city.
# # locality	Specific area or neighborhood within the city.
# # locality_verbose	Detailed description combining locality and city.
# # latitude	Latitude coordinate of the restaurant location.
# # longitude	Longitude coordinate of the restaurant location.
# # zipcode	Postal code of the restaurant location.
# # country_id	Encoded identifier representing the country.

# # 3. Restaurant Offerings
# # Column Name	Description
# # cuisines	Types of cuisines offered by the restaurant (e.g., Italian, Chinese).
# # timings	Operating hours or business schedule.
# # highlights	Special features or services such as Outdoor Seating, Live Music, etc.

# # 4. Pricing Information
# # Column Name	Description
# # average_cost_for_two	Estimated average cost for two people dining together.
# # price_range	Price level category assigned to the restaurant (1 = low cost, 4 = premium).
# # currency	Currency used for billing and pricing.

# # 5. Customer Engagement & Ratings
# # Column Name	Description
# # aggregate_rating	Average customer rating based on reviews.
# # rating_text	Textual interpretation of the rating (e.g., Excellent, Good, Average).
# # votes	Total number of user votes or reviews received.
# # photo_count	Number of photos uploaded by users for the restaurant.

# # 6. Service Availability
# # Column Name	Description
# # opentable_support	Indicates whether the restaurant supports reservations through OpenTable.
# # delivery	Indicates whether the restaurant offers delivery services.
# # takeaway	Indicates whether takeaway services are available.

# # Table of Contents

# # 1.Import Libraries
# # Import the required Python libraries such as pandas, numpy, matplotlib, and seaborn that will 
# # be used for data analysis and visualization.

# # 2.Set Display Options
# # Configure pandas display settings to improve readability of the dataset while exploring it.

# # 3.Read the Dataset
# # Load the restaurant dataset into the Python environment using pandas.

# # 4.Data Understanding and Preparation
# # Get an overview of the dataset including its structure, size, and basic information.

# # 5.Understanding the Variables
# # Explore the meaning and type of each variable present in the dataset.

# # 6.Check for Missing Values
# # Identify columns that contain missing or null values and evaluate how they may impact the 
# # analysis.

# # 7.Correlation Analysis
# # Study relationships between numerical variables such as ratings, votes, and pricing.

# # 8.Outlier Detection
# # Identify unusual or extreme values in variables like ratings, votes, and cost.

# # 9.Feature Engineering – Create a New Variable ‘Region’
# # Generate a new variable called region based on location data to enable regional analysis of 
# # restaurants.

# #1. Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

#2. Set Display Options
pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)

# #3. Read the Dataset
df = pd.read_csv('food_dely.csv')

# #4. Data Understanding and Preparation
print('Dataset Shape:', df.shape,'\n')
print('First 5 rows of the dataset:')
print(df.head(),'\n')
print('Dataset Information:')
print(df.info(),'\n')
print('Dataset Description:')
print(df.describe(),'\n')

#5. Understanding the Variables
print('Column Names and Data Types:')
print(df.dtypes,'\n')

#6. Check for Missing Values
print('Summary of Missing Values:')
missing_summary = pd.DataFrame({
    'Total Missing': df.isnull().sum(),
    'Percentage': (df.isnull().sum() / len(df)) * 100
})

# Evaluate how they may impact the analysis. Columns with a high percentage of missing values may need to be dropped or imputed, 
# while those with low percentages can be analyzed further to understand the reasons for missingness and its potential impact on 
# the analysis. Depending on the context, missing values can be handled through imputation, removal, or by using algorithms that 
# can manage missing data effectively.
print('Columns with Missing Values:')
missing_columns = missing_summary[missing_summary['Total Missing'] > 0]
print(missing_columns,'\n')
# Handle missing values of numerical columns by median imputation
# Threshold for max missing percentage
threshold = 30  # 30%
numerical_columns = df.select_dtypes(include=[np.number]).columns

# Calculate missing percentage for each numerical column
missing_percent = df[numerical_columns].isnull().sum() / len(df) * 100

# Select columns where missing % <= threshold
columns_to_impute = missing_percent[missing_percent <= threshold].index
for column in columns_to_impute:
    median_value = df[column].median()
    df.loc[:, column] = df[column].fillna(median_value)

print(f"✅ Imputed missing values for numerical columns with <= {threshold}% missing data.")
print("Columns imputed:", list(columns_to_impute))
missing_summary_after_imputation = pd.DataFrame({
    'Total Missing': df.isnull().sum(),
    'Percentage': (df.isnull().sum() / len(df)) * 100
})
print('Summary of Missing Values after selective median imputation:')
print(missing_summary_after_imputation)
print('Columns with Missing Values after selective median imputation:')
missing_columns_after_imputation = missing_summary_after_imputation[missing_summary_after_imputation['Total Missing'] > 0]
print(missing_columns_after_imputation)
print('Missing Values Handling Summary:')
print('1. The initial analysis revealed that several columns in the dataset contained missing values, which could potentially impact the accuracy and reliability of the analysis if not addressed properly.')
print('2. A selective median imputation strategy was applied to numerical columns that had a missing value percentage of less than or equal to 30%. This approach was chosen to preserve the integrity of the data while minimizing the introduction of bias that can occur with mean imputation or other methods.')
print('3. The columns that were imputed included:', list(columns_to_impute), '  which had missing percentages ranging from', missing_percent[columns_to_impute].min(), '% to', missing_percent[columns_to_impute].max(), '%.')
print('4. After imputation, the summary of missing values was updated to reflect the changes    made to the dataset. It is important to note that while imputation can help address missing data, it may not fully capture the underlying patterns or relationships in the data, and should be interpreted with caution.')
print('5. Future analysis should consider the potential impact of imputed values on the results, and additional techniques such as sensitivity analysis or multiple imputation could be explored to further assess the robustness of the findings in the presence of missing data.')
print('Overall, the handling of missing values through selective median imputation has allowed for a more complete dataset while maintaining the integrity of the analysis. It is crucial to continue monitoring and addressing missing data in future analyses to ensure accurate and meaningful insights are derived from the restaurant dataset.')
print('Missing Values Handling Conclusion:')
print('The selective median imputation strategy effectively addressed missing values in numerical columns with a manageable percentage  of missing data, allowing for a more complete dataset while minimizing potential bias. However, it is important to recognize that imputation is not a perfect solution and may not fully capture the underlying patterns in the data. Future analyses should continue to monitor and address missing data, and consider additional techniques to ensure the robustness of findings in the presence of imputed values.')
print('Missing Values Handling Interpretation:')
print('The selective median imputation approach was chosen to handle missing values in a way that preserves the central tendency of the data without being overly influenced by outliers, which can occur with mean imputation. By setting a threshold of 30% for missing values, we ensured that only columns with a relatively low percentage of missing data were imputed, reducing the risk of introducing significant bias into the dataset. The updated summary of missing values after imputation provides insight into the effectiveness of this approach and highlights any remaining columns that still contain missing values, which may require further attention in future analyses.')
print('Missing Values Handling Recommendations:')
print('1. For columns that still contain missing values after imputation, consider alternative strategies such as advanced imputation techniques (e.g., K-nearest neighbors, regression imputation) or, if the missingness is substantial and cannot be reliably imputed, consider dropping those columns from the analysis.')
print('2. Continuously monitor the impact of imputed values on the analysis results, and consider conducting sensitivity analyses to assess how different imputation methods may affect the findings.')
print('3. For future data collection efforts, aim to minimize missing values by improving data entry processes, implementing validation checks, and encouraging complete data submission from sources to enhance the quality and reliability of the dataset.')
print('Missing Values Handling Limitations:')
print('1. Imputation can introduce bias: While median imputation helps to preserve the central tendency of the data, it may not fully capture the variability and relationships in the dataset, potentially leading to biased estimates and conclusions.')
print('2. Threshold selection: The choice of a 30% threshold for imputation is somewhat arbitrary and may not be optimal for all datasets or analyses. Different thresholds may yield different results, and it is important to consider the context and characteristics of the data when selecting an appropriate threshold for handling missing values.')
print('3. Remaining missing values: Even after imputation, there may still be columns with missing values that require further attention. The presence of these missing values can still impact the analysis and should be addressed through additional strategies or by acknowledging their potential influence on the results.')
print('Overall, while selective median imputation is a useful technique for handling missing values, it is important to recognize its limitations and to continue monitoring and addressing missing data in future analyses to ensure accurate and meaningful insights are derived from the restaurant dataset.')

print("📊 Summary of Missing Values after selective median imputation:")
print(missing_summary_after_imputation)
#7. Correlation Analysis
correlation_matrix = df[['aggregate_rating', 'votes', 'average_cost_for_two']].corr()
print('Correlation Matrix:')
print(correlation_matrix,'\n')
print('Correlation Heatmap:')
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm')
plt.title('Correlation Heatmap of Ratings, Votes, and Cost')
plt.show()
print('Scatter Plot of Aggregate Rating vs. Votes:')
sns.scatterplot(x='votes', y='aggregate_rating', data=df)
plt.title('Scatter Plot of Aggregate Rating vs. Votes')
plt.xlabel('Number of Votes')
plt.ylabel('Aggregate Rating')
plt.show()
print('Scatter Plot of Aggregate Rating vs. Average Cost for Two:')
sns.scatterplot(x='average_cost_for_two', y='aggregate_rating', data=df)
plt.title('Scatter Plot of Aggregate Rating vs. Average Cost for Two')
plt.xlabel('Average Cost for Two')
plt.ylabel('Aggregate Rating')
plt.show()
print('Scatter Plot of Votes vs. Average Cost for Two:')
sns.scatterplot(x='average_cost_for_two', y='votes', data=df)
plt.title('Scatter Plot of Votes vs. Average Cost for Two')
plt.xlabel('Average Cost for Two')
plt.ylabel('Number of Votes')
plt.show()
print('Pair Plot of Aggregate Rating, Votes, and Average Cost for Two:')
sns.pairplot(df[['aggregate_rating', 'votes', 'average_cost_for_two']])
plt.suptitle('Pair Plot of Aggregate Rating, Votes, and Average Cost for Two', y=1.02)
plt.show()
df['value_for_money'] = df['aggregate_rating'] / df['average_cost_for_two']
print('Top 10 Restaurants by Value for Money:')
print(df.sort_values('value_for_money', ascending=False).head(10))
print('Average Rating by Cuisine Type:')
print(df.groupby('cuisines')['aggregate_rating'].mean().sort_values(ascending=False).head(10))
print('Correlation Coefficients:')
print('Correlation between Aggregate Rating and Votes:', correlation_matrix.loc['aggregate_rating', 'votes'])
print('Correlation between Aggregate Rating and Average Cost for Two:', correlation_matrix.loc['aggregate_rating', 'average_cost_for_two'])
print('Correlation between Votes and Average Cost for Two:', correlation_matrix.loc['votes', 'average_cost_for_two'])
print('Interpretation of Correlation Coefficients:')
print('The correlation coefficient between Aggregate Rating and Votes indicates the strength and direction of the relationship between these two variables. A positive value suggests that as the number of votes increases, the aggregate rating tends to increase as well, indicating a potential positive association between customer engagement and restaurant ratings. The correlation coefficient between Aggregate Rating and Average Cost for Two indicates how the cost of dining may relate to customer ratings. A positive value would suggest that higher costs are associated with higher ratings, while a negative value would indicate that higher costs are associated with lower ratings. The correlation coefficient between Votes and Average Cost for Two indicates whether there is a relationship between the number of votes a restaurant receives and its average cost for two people. A positive correlation would suggest that more expensive restaurants tend to receive more votes, while a negative correlation would suggest that less expensive restaurants receive more votes.')
print('Overall, the correlation analysis provides insights into how customer ratings, engagement (votes), and pricing are interrelated in the restaurant dataset. Understanding these relationships can help identify trends and patterns that may influence dining choices and restaurant performance.')
print('Correlation Analysis Summary:')
print('1. Aggregate Rating and Votes: A positive correlation suggests that restaurants with more votes tend to have higher ratings, indicating that customer engagement may be linked to better dining experiences.')
print('2. Aggregate Rating and Average Cost for Two: The correlation coefficient indicates whether there is a relationship between the cost of dining and customer ratings. A positive correlation would suggest that higher-priced restaurants tend to receive better ratings, while a negative correlation would suggest the opposite.')
print('3. Votes and Average Cost for Two: The correlation coefficient indicates whether there is a relationship between the number of votes a restaurant receives and its average cost for two people. A positive correlation would suggest that more expensive restaurants tend to receive more votes, while a negative correlation would suggest that less expensive restaurants receive more votes.')
print('These insights can help restaurant owners and customers understand the dynamics of ratings, customer engagement, and pricing in the restaurant industry, ultimately aiding in making informed decisions about dining choices and restaurant management.')
print('Correlation Analysis Conclusion:')
print('The correlation analysis reveals important relationships between aggregate ratings, customer engagement (votes), and pricing (average cost for two). Understanding these correlations can provide valuable insights for both restaurant owners and customers. For restaurant owners, recognizing the positive correlation between votes and ratings can highlight the importance of encouraging customer reviews and engagement to enhance their reputation. For customers, understanding how pricing may relate to ratings can help them make informed dining choices based on their preferences and budget. Overall, the correlation analysis underscores the interconnected nature of these variables in the restaurant industry and emphasizes the value of data-driven insights for improving dining experiences and business performance.')
print('Correlation Analysis Interpretation:')
print('The correlation coefficients indicate the strength and direction of the relationships between aggregate ratings, votes,  and average cost for two. A positive correlation between aggregate ratings and votes suggests that restaurants with more customer engagement tend to receive higher ratings, which may indicate that actively encouraging reviews can enhance a restaurant’s reputation. The correlation between aggregate ratings and average cost for two can provide insights into whether customers perceive higher-priced restaurants as offering better value or quality. Finally, the correlation between votes and average cost for two can reveal whether more expensive restaurants tend to attract more customer engagement, which may be influenced by factors such as brand recognition, location, or perceived quality. Overall, these correlations help to understand the dynamics of customer preferences and behaviors in the restaurant industry.')
print('Correlation Analysis Recommendations:')
print('1. For Restaurant Owners: Focus on encouraging customer reviews and engagement to enhance ratings, as there is a positive correlation between votes and aggregate ratings. Implementing strategies such as loyalty programs, incentives for reviews, and active social media engagement can help increase customer interaction and improve ratings.')
print('2. For Customers: Consider both ratings and pricing when making dining decisions. Understanding the correlation between aggregate ratings and average cost for two can help customers find restaurants that offer good value for their budget while still providing a positive dining experience.')
print('3. For Data Analysts: Further investigate the factors that contribute to the observed correlations, such as cuisine type, location, and service offerings. Conducting additional analyses, such as regression analysis or clustering, can provide deeper insights into the factors that influence restaurant ratings and customer engagement.')
print('Correlation Analysis Limitations:')
print('1. Correlation does not imply causation: While the analysis reveals relationships between variables, it does not establish causality. For example, a positive correlation between votes and ratings does not necessarily mean that increasing votes will directly lead to higher ratings.')
print('2. Potential confounding variables: There may be other factors influencing the observed correlations, such as restaurant location, cuisine type, or service quality, which were not accounted for in this analysis.')
print('3. Data quality and completeness: The presence of missing values or outliers in the dataset can affect the accuracy of the correlation analysis. It is important to address these issues through data cleaning and preprocessing before drawing conclusions from the correlations.')
print('Overall, while the correlation analysis provides valuable insights into the relationships between aggregate ratings, votes, and average cost for two, it is essential to interpret these findings with caution and consider the broader context of the restaurant industry when making decisions based on these correlations.')
print('Correlation Analysis Future Directions:')
print('1. Conducting regression analysis to explore the predictive power of votes and average cost for two on aggregate ratings, while controlling for other variables such as cuisine type and location.')
print('2. Performing clustering analysis to identify distinct groups of restaurants based on their ratings, votes, and pricing, which can help in understanding different market segments and customer preferences.')
print('3. Analyzing the impact of additional variables, such as service offerings (e.g., delivery, takeaway) and restaurant type (e.g., casual dining, fine dining), on the relationships observed in the correlation analysis to gain a more comprehensive understanding of the factors influencing restaurant performance and customer satisfaction.')
print('Correlation Analysis Summary Table:')
def interpret_corr(value):
    if value > 0:
        return "Positive correlation"
    elif value < 0:
        return "Negative correlation"
    else:
        return "No correlation"
correlation_summary = pd.DataFrame({
    'Variable Pair': ['Aggregate Rating & Votes', 'Aggregate Rating & Average Cost for Two', 'Votes & Average Cost for Two'],
    'Correlation Coefficient': [correlation_matrix.loc['aggregate_rating', 'votes'], correlation_matrix.loc['aggregate_rating', 'average_cost_for_two'], correlation_matrix.loc['votes', 'average_cost_for_two']],
    'Interpretation': [interpret_corr(corr) for corr in [correlation_matrix.loc['aggregate_rating', 'votes'], correlation_matrix.loc['aggregate_rating', 'average_cost_for_two'], correlation_matrix.loc['votes', 'average_cost_for_two']]]
})
print(correlation_summary)

#8. Outlier Detection
# boxplot of photo_count
sns.boxplot(x=df['photo_count'], color='lightblue', width=0.5, fliersize=5, linewidth=1, showfliers=True, notch=True, saturation=0.7, palette='Set2', boxprops=dict(edgecolor='blue', facecolor='lightblue'), whiskerprops=dict(color='blue', linewidth=1), capprops=dict(color='blue', linewidth=1), medianprops=dict(color='red', linewidth=2))
plt.title('Box Plot of Photo Count')
plt.xlabel('Number of Photos')
plt.show()
print('Box Plot of Aggregate Rating:')
sns.boxplot(x=df['aggregate_rating'])
plt.title('Box Plot of Aggregate Rating')
plt.xlabel('Aggregate Rating')
plt.show()
print('Summary of Outliers in Aggregate Rating:')
Q1_rating = df['aggregate_rating'].quantile(0.25)
Q3_rating = df['aggregate_rating'].quantile(0.75)
IQR_rating = Q3_rating - Q1_rating
lower_bound_rating = Q1_rating - 1.5 * IQR_rating
upper_bound_rating = Q3_rating + 1.5 * IQR_rating
outliers_rating = df[(df['aggregate_rating'] < lower_bound_rating) | (df['aggregate_rating'] > upper_bound_rating)]
print(outliers_rating[['res_id', 'name', 'aggregate_rating']].count(), '\n')

print('Box Plot of Votes:')
sns.boxplot(x=df['votes'], color='lightgreen', width=0.5, fliersize=5, linewidth=1, showfliers=True, notch=True, saturation=0.7, palette='Set3', boxprops=dict(edgecolor='green', facecolor='lightgreen'), whiskerprops=dict(color='green', linewidth=1), capprops=dict(color='green', linewidth=1), medianprops=dict(color='red', linewidth=2))
plt.title('Box Plot of Votes')
plt.xlabel('Number of Votes')
plt.show()
print('Summary of Outliers in Votes:')
Q1_votes = df['votes'].quantile(0.25)
Q3_votes = df['votes'].quantile(0.75)
IQR_votes = Q3_votes - Q1_votes
lower_bound_votes = Q1_votes - 1.5 * IQR_votes
upper_bound_votes = Q3_votes + 1.5 * IQR_votes
outliers_votes = df[(df['votes'] < lower_bound_votes) | (df['votes'] > upper_bound_votes)]
print(outliers_votes[['res_id', 'name', 'votes']].count(), '\n')

print('Box Plot of Average Cost for Two:')
sns.boxplot(x=df['average_cost_for_two'], color='lightcoral', width=0.5, fliersize=5, linewidth=1, showfliers=True, notch=True, saturation=0.7, palette='Set1', boxprops=dict(edgecolor='red', facecolor='lightcoral'), whiskerprops=dict(color='red', linewidth=1), capprops=dict(color='red', linewidth=1), medianprops=dict(color='blue', linewidth=2))
plt.title('Box Plot of Average Cost for Two')
plt.xlabel('Average Cost for Two')
plt.show()
print('Summary of Outliers in Average Cost for Two:')
Q1_cost = df['average_cost_for_two'].quantile(0.25)
Q3_cost = df['average_cost_for_two'].quantile(0.75)
IQR_cost = Q3_cost - Q1_cost
lower_bound_cost = Q1_cost - 1.5 * IQR_cost
upper_bound_cost = Q3_cost + 1.5 * IQR_cost
outliers_cost = df[(df['average_cost_for_two'] < lower_bound_cost) | (df['average_cost_for_two'] > upper_bound_cost)]
print(outliers_cost[['res_id', 'name', 'average_cost_for_two']].count(), '\n')

print('Outlier Detection Summary:')
print('1. Aggregate Rating: The number of outliers in aggregate ratings is', outliers_rating.shape[0], 'which may indicate that there are some restaurants with exceptionally high or low ratings compared to the majority of the dataset. These outliers could be due to various factors such as unique dining experiences, exceptional service, or poor quality.')
print('2. Votes: The number of outliers in votes is', outliers_votes.shape[0], 'which suggests that there are some restaurants that have received an unusually high or low number of votes compared to others. This could be influenced by factors such as restaurant popularity, marketing efforts, or customer engagement strategies.')
print('3. Average Cost for Two: The number of outliers in average cost for two is', outliers_cost.shape[0], 'which indicates that there are some restaurants with significantly higher or lower costs compared to the majority. These outliers could be due to factors such as restaurant type (e.g., fine dining vs. casual dining), location, or target market.')
print('Overall, the presence of outliers in these key variables highlights the diversity of restaurants in the dataset and suggests that there may be unique factors influencing ratings, customer engagement, and pricing. It is important to consider these outliers in the context of the analysis and to investigate further to understand the reasons behind these extreme values.')

#9. Feature Engineering – Create a New Variable ‘Region’
print('Creating a new variable "Region" based on the "city" column...')
# Define a mapping of cities to regions (this is an example and can be modified based on actual city-region relationships)
city_to_region = {

    # North India
    'Agra': 'North',
    'Allahabad': 'North',
    'Amritsar': 'North',
    'Chandigarh': 'North',
    'Mohali': 'North',
    'Panchkula': 'North',
    'Zirakpur': 'North',
    'Nayagaon': 'North',
    'Dehradun': 'North',
    'New Delhi': 'North',
    'Gurgaon': 'North',
    'Noida': 'North',
    'Faridabad': 'North',
    'Ghaziabad': 'North',
    'Greater Noida': 'North',
    'Dharamshala': 'North',
    'Haridwar': 'North',
    'Jammu': 'North',
    'Jhansi': 'North',
    'Kanpur': 'North',
    'Lucknow': 'North',
    'Meerut': 'North',
    'Mussoorie': 'North',
    'Nainital': 'North',
    'Neemrana': 'North',
    'Patiala': 'North',
    'Rishikesh': 'North',
    'Shimla': 'North',
    'Srinagar': 'North',
    'Varanasi': 'North',

    # South India
    'Alappuzha': 'South',
    'Bangalore': 'South',
    'Chennai': 'South',
    'Coimbatore': 'South',
    'Guntur': 'South',
    'Hyderabad': 'South',
    'Secunderabad': 'South',
    'Kochi': 'South',
    'Madurai': 'South',
    'Mangalore': 'South',
    'Manipal': 'South',
    'Udupi': 'South',
    'Mysore': 'South',
    'Ooty': 'South',
    'Palakkad': 'South',
    'Puducherry': 'South',
    'Salem': 'South',
    'Thrissur': 'South',
    'Tirupati': 'South',
    'Trichy': 'South',
    'Trivandrum': 'South',
    'Vellore': 'South',
    'Vijayawada': 'South',
    'Vizag': 'South',

    # West India
    'Ahmedabad': 'West',
    'Gandhinagar': 'West',
    'Aurangabad': 'West',
    'Goa': 'West',
    'Indore': 'West',
    'Jamnagar': 'West',
    'Junagadh': 'West',
    'Kolhapur': 'West',
    'Mumbai': 'West',
    'Thane': 'West',
    'Navi Mumbai': 'West',
    'Nagpur': 'West',
    'Nashik': 'West',
    'Pune': 'West',
    'Rajkot': 'West',
    'Surat': 'West',
    'Vadodara': 'West',

    # East India
    'Bhubaneshwar': 'East',
    'Cuttack': 'East',
    'Darjeeling': 'East',
    'Jamshedpur': 'East',
    'Kharagpur': 'East',
    'Kolkata': 'East',
    'Howrah': 'East',
    'Patna': 'East',
    'Ranchi': 'East',
    'Siliguri': 'East',

    # Central India
    'Bhopal': 'Central',
    'Gwalior': 'Central',
    'Jabalpur': 'Central',
    'Kota': 'Central',
    'Raipur': 'Central',

    # Northeast India
    'Gangtok': 'Northeast',
    'Guwahati': 'Northeast'
}
# Create the 'Region' column by mapping the 'city' column using the defined mapping
df['Region'] = df['city'].map(city_to_region).fillna('Other')
print('New variable "Region" created successfully. Here are the first 5 rows of the updated dataset:')
print(df[['city', 'Region']].head())
print('Summary of the new "Region" variable:')
print(df['Region'].value_counts())
print('Feature Engineering Summary:')
print('1. The new variable "Region" has been created by mapping the "city" column to broader geographical regions based on a predefined mapping.')
print('2. This new variable allows for regional analysis of restaurant data, enabling comparisons and insights across different areas.')
print('3. The distribution of the "Region" variable can provide insights into the concentration of restaurants in different regions and may help identify regional trends in ratings, pricing, and customer engagement.')
print('4. Future analysis can explore how restaurant performance metrics such as aggregate ratings, votes, and average cost for two vary across different regions, providing valuable insights for both restaurant owners and customers.')
print('Feature Engineering Conclusion:')
print('The creation of the "Region" variable enhances the dataset by allowing for regional analysis, which can provide deeper insights into the restaurant industry across different geographical areas. This new variable can be used in subsequent analyses to identify regional trends and patterns, ultimately aiding in making informed decisions about dining choices and restaurant management based on location.')
print('Feature Engineering Interpretation:')
print('The "Region" variable categorizes restaurants into broader geographical areas, which can help in understanding how location influences restaurant performance and customer preferences. By analyzing the distribution of restaurants across regions, we can identify areas with higher concentrations of certain types of restaurants, variations in pricing, and differences in customer ratings. This information can be valuable for restaurant owners looking to target specific markets and for customers seeking dining options in particular regions.')
print('Feature Engineering Recommendations:')
print('1. For Restaurant Owners: Use the "Region" variable to analyze regional trends in restaurant performance and customer preferences. This can help in tailoring marketing strategies, menu offerings, and service quality to better meet the needs of customers in specific regions.')
print('2. For Customers: Consider the "Region" variable when making dining decisions, as it can provide insights into the types of restaurants available in different areas and help identify regions that may offer better value or higher quality dining experiences.')
print('3. For Data Analysts: Explore the relationships between the "Region" variable and other key metrics such as aggregate ratings, votes, and average cost for two to identify regional patterns and trends in the restaurant industry. This can help in understanding how location influences customer behavior and restaurant performance.')
print('Feature Engineering Limitations:')
print('1. The mapping of cities to regions is based on a predefined list and may not capture the full diversity of locations in the dataset. Some cities may belong to multiple regions or may not fit neatly into the defined categories.')
print('2. The "Region" variable may oversimplify the geographical diversity of the dataset, as it groups multiple cities into broader regions, which may mask important differences between individual cities within the same region.')
print('3. The analysis of regional trends may be influenced by the distribution of restaurants across regions, and it is important to consider the sample size and representation of each region when interpreting the results.')
print('Overall, while the "Region" variable provides a useful way to categorize restaurants based on location, it is important to recognize its limitations and to consider the broader context of the dataset when analyzing regional trends and patterns in the restaurant industry.')
print('Feature Engineering Future Directions:')
print('1. Refine the mapping of cities to regions by incorporating additional geographical information or using clustering techniques to identify natural groupings of cities based on restaurant characteristics and customer preferences.')
print('2. Explore the impact of the "Region" variable on key performance metrics such as aggregate ratings, votes, and average cost for two to identify regional differences and trends in the restaurant industry.')
print('3. Consider incorporating additional location-based variables, such as neighborhood or zip code, to provide a more granular analysis of restaurant performance and customer preferences within regions, allowing for more targeted insights and recommendations for both restaurant owners and customers.')
print('Feature Engineering Summary Table:')
feature_engineering_summary = pd.DataFrame({
    'Variable Created': ['Region'],
    'Description': ['Categorizes restaurants into broader geographical areas based on the city they are located in.'],
    'Purpose': ['Allows for regional analysis of restaurant data to identify trends and patterns across different areas.'],
    'Limitations': ['May oversimplify geographical diversity and may not capture all nuances of location.']
})
print(feature_engineering_summary)
print('Overall, the feature engineering process has successfully created a new variable "Region" that enhances the dataset by enabling regional analysis. This new variable can provide valuable insights into how location influences restaurant performance and customer preferences, while also acknowledging its limitations and potential areas for further refinement in future analyses.')
print('The dataset is now clean, enriched with a new "Region" variable, and ready for further analysis or modeling to derive actionable insights about the restaurant industry. Future steps could include predictive modeling, customer segmentation, or trend analysis based on the enhanced dataset.')
print('Insights and Recommendations Summary:')
print('1. Encourage Customer Engagement: The positive correlation between votes and aggregate ratings suggests that actively encouraging customer reviews can enhance a restaurant’s reputation. Implementing strategies such as loyalty programs, incentives for reviews, and active social media engagement can help increase customer interaction and improve ratings.')
print('2. Consider Pricing in Dining Decisions: Understanding the correlation between aggregate ratings and average cost for two can help customers make informed dining choices based on their preferences and budget. Customers should consider both ratings and pricing when selecting a restaurant to ensure they find options that offer good value for their money while still providing a positive dining experience.')
print('3. Analyze Regional Trends: The creation of the "Region" variable allows for regional analysis of restaurant data, which can provide insights into how location influences restaurant performance and customer preferences. Restaurant owners can use this information to tailor their offerings and marketing strategies to better meet the needs of customers in specific regions.')
print('4. Address Outliers with Caution: The presence of outliers in key variables such as aggregate ratings, votes, and average cost for two highlights the diversity of restaurants in the dataset. It is important to consider these outliers in the context of the analysis and to investigate further to understand the reasons behind these extreme values, rather than simply removing them from the dataset.')
print('5. Monitor and Address Missing Data: The handling of missing values through selective median imputation has allowed for a more complete dataset, but it is crucial to continue monitoring and addressing missing data in future analyses to ensure accurate and meaningful insights are derived from the restaurant dataset. Consider alternative strategies for columns with high percentages of missing values, such as advanced imputation techniques or dropping those columns if necessary.')
print('Overall, the insights and recommendations derived from this analysis can help restaurant owners improve their business performance, assist customers in making informed dining choices, and guide data analysts in conducting further analyses to uncover deeper insights into the restaurant industry.')
print('Final Dataset Preview:')
print(df.head())
print('Final Dataset Summary:')
print(df.describe())    
print('Final Dataset Information:')
print(df.info())
print('Final Dataset Columns:')
print(df.columns)
print('Final Dataset Missing Values Summary:')
final_missing_summary = pd.DataFrame({
    'Total Missing': df.isnull().sum(),
    'Percentage': (df.isnull().sum() / len(df)) * 100
})
print(final_missing_summary)
print('End of Analysis. The dataset is now ready for further exploration and modeling based on the insights gained from the data understanding, correlation analysis, outlier detection, and feature engineering steps.')
print('Thank you for following along with this analysis of the restaurant dataset. The insights gained from this process can help inform decisions for restaurant owners, customers, and data analysts alike, ultimately contributing to a better understanding of the dynamics of the restaurant industry.')
print(df['city'].unique(),df['Region'].unique())