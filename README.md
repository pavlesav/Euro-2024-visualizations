# Euro-2024-Visualizations

Comprehensive visualizations and analysis of UEFA Euro 2024 using StatsBomb event data.

## 🚀 Live Dashboard

**[Access the interactive Streamlit app here](https://euro-2024-visualizations-paci.streamlit.app/)**

Explore pass networks, player heatmaps, shooting analysis, and detailed player comparisons for all Euro 2024 matches.

## Features

- **Pass Network Analysis**: Visualize team passing patterns with interactive node-based networks
- **Player Heatmaps**: Compare player positioning and activity intensity across matches
- **Shot Maps**: Analyze shooting locations, outcomes, and shot types with detailed filtering
- **Player Performance Comparison**: Compare two players side-by-side with radar charts and key statistics
- **Interactive Filters**: Select tournaments, matches, teams, and players dynamically
- **Publication-Ready Visualizations**: Dark theme with customizable color schemes

## Example Views

### Pass Network
View team passing patterns with player positions and pass frequency visualization.

![Pass Network - Spain vs England Final](figures/pass_network.png)

### Shot Map
Analyze shooting patterns with detailed outcome tracking and body part statistics.

![Shot Map - Cristiano Ronaldo](figures/shot_map.png)

### Player Analysis Dashboard
Detailed performance metrics and radar charts for player comparison.

![Player Analysis - Luka Modrić vs Jude Bellingham](figures/player_radars.png)

### Player Heatmaps
Compare player activity and positioning across different matches.

![Player Heatmaps - Modrić vs Bellingham](figures/player_heatmaps.png)


## How to Use

1. Visit the [live Streamlit app](https://euro-2024-visualizations-paci.streamlit.app/)
2. Select a view from the sidebar:
   - **Pass Network**: Analyze team passing patterns
   - **Player Analysis**: Compare individual player performance
   - **Shot Map**: Explore shooting data by player or team
3. Use the filters to select tournament phases, matches, teams, and players
4. Hover over visualizations for interactive details

## Data

- All data sourced from **StatsBomb** event data for UEFA Euro 2024
- Data rights and ownership belong to StatsBomb

## Requirements (for local development)

- Python 3.8+
- pandas
- matplotlib
- plotly
- streamlit
- numpy

## License

MIT License

---

## Future Enhancements

- Defensive line height analysis (possession vs. out-of-possession)
- Team compactness metrics
- Offside trap synchronization analysis
- Expected threat (xT) passing networks
- Usage rate analytics