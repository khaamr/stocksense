#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>

int main(int argc, char** argv) {
    if (argc != 3) return 1;
    const double under = std::stod(argv[1]);
    const double over = std::stod(argv[2]);
    if (under <= 0 || over <= 0) return 2;

    double order, demand, total = 0, served = 0, excess = 0, shortage = 0;
    int rows = 0;
    while (std::cin >> order >> demand) {
        if (!std::isfinite(order) || !std::isfinite(demand) || order < 0 || demand < 0)
            return 3;
        total += demand;
        served += std::min(order, demand);
        excess += std::max(order - demand, 0.0);
        shortage += std::max(demand - order, 0.0);
        ++rows;
    }
    if (!std::cin.eof() || rows == 0) return 4;
    std::cout << std::setprecision(12)
              << "{\"rows\":" << rows
              << ",\"fill_rate\":" << (total > 0 ? served / total : 1)
              << ",\"excess\":" << excess
              << ",\"shortage\":" << shortage
              << ",\"mean_cost\":" << (under * shortage + over * excess) / rows
              << "}\n";
}
